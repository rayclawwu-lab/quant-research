import os
import glob
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

DATA_DIR = "./data"
TSMC_DIR = "./data/2330"
PROCESSED_FILE = "./data/liquidity_features_v1.pt"

LOOKBACK_WINDOW = 20 # 20 * 5min = 100 mins
NUM_FEATURES = 8
TIME_BUDGET = 280

def get_valid_series(df, col_names):
    """回傳第一個存在的有效欄位，並過濾掉 '--'"""
    for col in col_names:
        if col in df.columns:
            s = df[col].copy()
            s.replace('--', np.nan, inplace=True)
            if s.notna().any():
                return pd.to_numeric(s, errors='coerce')
    return pd.Series(0.0, index=df.index)

def process_symbol_data(file_pattern, prefix=""):
    files = glob.glob(file_pattern)
    df_list = []
    
    for f in files:
        try:
            # 讀取全部欄位，避免 KeyError
            df = pd.read_csv(f, encoding='utf-8', low_memory=False)
            
            # 清理無效資料
            if '成交' not in df.columns:
                continue
                
            df['成交'].replace('--', np.nan, inplace=True)
            df.dropna(subset=['成交'], inplace=True)
            
            # 動態匹配欄位 (相容 FITX 與 TSMC 的欄位差異)
            price = pd.to_numeric(df['成交'], errors='coerce')
            
            # 大單：累計委買 - 累計委賣
            bid_vol = get_valid_series(df, ['累計委買(全)', '累計委買', '總委買'])
            ask_vol = get_valid_series(df, ['累計委賣(全)', '累計委賣', '總委賣'])
            big_order = bid_vol - ask_vol
            
            # 小單：累委買筆 - 累委賣筆
            bid_cnt = get_valid_series(df, ['累委買筆(全)', '累委買筆', '累買成筆'])
            ask_cnt = get_valid_series(df, ['累委賣筆(全)', '累委賣筆', '累賣成筆'])
            retail_order = bid_cnt - ask_cnt
            
            # 多空力道：外盤 - 內盤
            ask_exec = get_valid_series(df, ['外盤'])
            bid_exec = get_valid_series(df, ['內盤'])
            trade_pressure = ask_exec - bid_exec
            
            # 建立時間索引
            df['Datetime'] = pd.to_datetime(df['交易日期'] + ' ' + df['時間'])
            
            clean_df = pd.DataFrame({
                'Datetime': df['Datetime'],
                'Price': price,
                'Big_Order': big_order,
                'Retail_Order': retail_order,
                'Trade_Pressure': trade_pressure
            }).set_index('Datetime')
            
            clean_df.dropna(subset=['Price'], inplace=True)
            
            # 重採樣至 5 分鐘 K 線
            df_resampled = clean_df.resample('5min').last().dropna(subset=['Price'])
            
            # 對於某些無資料的欄位填補 0
            df_resampled.fillna(0, inplace=True)
            
            # 計算變化量 (Delta)，這是動能的關鍵
            df_diff = pd.DataFrame(index=df_resampled.index)
            df_diff[f'{prefix}Return'] = df_resampled['Price'].pct_change()
            df_diff[f'{prefix}Diff_Big'] = df_resampled['Big_Order'].diff()
            df_diff[f'{prefix}Diff_Retail'] = df_resampled['Retail_Order'].diff()
            df_diff[f'{prefix}Diff_Pressure'] = df_resampled['Trade_Pressure'].diff()
            
            df_diff.dropna(inplace=True)
            df_diff['Date'] = df_diff.index.date
            df_list.append(df_diff)
            
        except Exception as e:
            print(f"Error processing {f}: {e}")
            
    if not df_list:
        return None
        
    return pd.concat(df_list).sort_index()


def prepare_data():
    if os.path.exists(PROCESSED_FILE):
        print("Loading pre-processed data...")
        return torch.load(PROCESSED_FILE, map_location="cpu")
        
    print("Processing FITX data...")
    fitx_df = process_symbol_data(os.path.join(DATA_DIR, "*FITX*.csv"), "FITX_")
    
    print("Processing 2330 data...")
    tsmc_df = process_symbol_data(os.path.join(TSMC_DIR, "*2330*.csv"), "2330_")
    
    if fitx_df is None or tsmc_df is None:
        raise ValueError("Failed to load data. Check paths.")
        
    print(f"FITX total bars: {len(fitx_df)}, 2330 total bars: {len(tsmc_df)}")
    
    print("Merging FITX and 2330 data...")
    # 透過時間索引合併台指期與台積電數據 (這會自動對齊時間，交集部分通常是 09:00 ~ 13:30)
    merged_df = fitx_df.join(tsmc_df.drop(columns=['Date']), how='inner')
    print(f"Merged total bars: {len(merged_df)}")
    
    all_features = []
    all_targets = []
    
    # 每天單獨處理，避免隔夜跳空影響序列
    for date, group in merged_df.groupby('Date'):
        if len(group) < LOOKBACK_WINDOW + 2:
            continue
            
        # 特徵欄位
        feature_cols = [
            'FITX_Return', 'FITX_Diff_Big', 'FITX_Diff_Retail', 'FITX_Diff_Pressure',
            '2330_Return', '2330_Diff_Big', '2330_Diff_Retail', '2330_Diff_Pressure'
        ]
        
        arr = group[feature_cols].values
        
        # 穩健標準化 (以當日波動率為基準)
        stds = np.std(arr, axis=0) + 1e-8
        arr = arr / stds
        
        # 目標是預測下一個 5 分鐘的台指期報酬
        target_returns = group['FITX_Return'].values
        
        for i in range(len(arr) - LOOKBACK_WINDOW - 1):
            seq_x = arr[i : i + LOOKBACK_WINDOW]
            seq_y = target_returns[i + LOOKBACK_WINDOW] 
            
            all_features.append(seq_x)
            all_targets.append(seq_y)
            
    if not all_features:
        raise ValueError("No sequences could be created. Check LOOKBACK_WINDOW and overlap.")
        
    X = torch.tensor(np.array(all_features), dtype=torch.float32)
    Y = torch.tensor(np.array(all_targets), dtype=torch.float32)
    
    # 切割訓練與驗證集 (80/20)
    split_idx = int(len(X) * 0.8)
    data = {
        "train_X": X[:split_idx],
        "train_Y": Y[:split_idx],
        "val_X": X[split_idx:],
        "val_Y": Y[split_idx:]
    }
    
    torch.save(data, PROCESSED_FILE)
    print(f"Saved processed data to {PROCESSED_FILE}. Train shape: {data['train_X'].shape}")
    return data

def make_dataloader(batch_size, seq_len, split, device="cpu"):
    data = prepare_data()
    X = data[f"{split}_X"].to(device)
    Y = data[f"{split}_Y"].to(device)
    
    num_samples = len(X)
    
    # 無限生成器，符合 autoresearch 框架
    while True:
        indices = torch.randint(0, num_samples, (batch_size,))
        yield X[indices], Y[indices].unsqueeze(1), 1 # Y shape: [batch, 1]


# =================================================================
# Custom Sortino & Drawdown Evaluation (資金管理核心)
# =================================================================
@torch.no_grad()
def evaluate_strategy(model, batch_size, device="cpu"):
    model.eval()
    data = prepare_data()
    X = data["val_X"].to(device)
    Y = data["val_Y"].to(device) 
    
    actions = []
    for i in range(0, len(X), batch_size):
        batch_x = X[i:i+batch_size]
        action = model(batch_x)
        actions.append(action)
        
    actions = torch.cat(actions).squeeze()
    
    # 交易成本 (假設 0.5 bps)
    transaction_cost = 0.00005
    
    # 計算 PnL (資金曲線)
    pnl = actions * Y
    
    action_diff = torch.zeros_like(actions)
    action_diff[1:] = torch.abs(actions[1:] - actions[:-1])
    action_diff[0] = torch.abs(actions[0])
    
    net_pnl = pnl - (action_diff * transaction_cost)
    
    # 累計權益曲線 (Equity Curve)
    equity_curve = torch.cumsum(net_pnl, dim=0)
    
    # 1. Sortino Ratio (重視下行風險)
    expected_return = net_pnl.mean()
    downside_returns = net_pnl[net_pnl < 0]
    downside_risk = downside_returns.std() if len(downside_returns) > 0 else 1e-8
    sortino = expected_return / (downside_risk + 1e-8)
    
    # 2. Maximum Drawdown (最大回撤控制)
    cumulative_max = torch.cummax(equity_curve, dim=0).values
    drawdowns = cumulative_max - equity_curve
    max_drawdown = torch.max(drawdowns).item()
    
    # 3. 整體策略分數：Sortino 減去重度回撤懲罰
    score = sortino.item() - (max_drawdown * 3.0) # 強烈懲罰回撤
    
    print(f"\n[Validation] Sortino: {sortino.item():.4f}, Max Drawdown: {max_drawdown:.4f}, Score: {score:.4f}")
    
    model.train()
    return -score # autoresearch 通常尋找最小值，所以回傳負分

if __name__ == "__main__":
    prepare_data()