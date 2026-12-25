import osimport osimport os
import json
import urllib.request
from datetime import datetime, timezone, timedelta
import yfinance as yf
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

tickers = {
    'N225': '^N225', 'SP500': '^GSPC', 'NASDAQ': '^IXIC',
    'SOX': '^SOX', 'USDJPY': 'JPY=X', 'US10Y': '^TNX', 'VIX': '^VIX'
}

raw_data = yf.download(list(tickers.values()), period='6y', progress=False)
close_df = raw_data['Close'].rename(columns={v: k for k, v in tickers.items()}).ffill().dropna()
n225_high = raw_data['High']['^N225'].reindex(close_df.index).ffill()
n225_low = raw_data['Low']['^N225'].reindex(close_df.index).ffill()

features = pd.DataFrame(index=close_df.index)
feature_labels = {
    'SOX_ret1d': 'SOX指数（半導体）前日比', 'VIX_ret1d': 'VIX指数（恐怖指数）前日比',
    'SP500_ret1d': 'S&P500 前日比', 'US10Y_ret1d': '米10年債利回り 前日比',
    'NASDAQ_ret1d': 'NASDAQ 前日比', 'USDJPY_ret1d': 'ドル円為替 前日比',
    'N225_ret1d': '日経平均 前日比', 'N225_ma_dev_5': '日経平均 5日移動平均乖離率',
    'N225_ma_dev_25': '日経平均 25日移動平均乖離率', 'N225_ma_dev_75': '日経平均 75日移動平均乖離率',
    'N225_RSI14': '日経平均 RSI(14日)', 'N225_BB_pos': 'ボリンジャーバンド位置'
}

for col in ('SP500', 'NASDAQ', 'SOX', 'USDJPY', 'US10Y', 'VIX'):
    features[f'{col}_ret1d'] = close_df[col].pct_change(1)
    features[f'{col}_ret5d'] = close_df[col].pct_change(5)

features['N225_ret1d'] = close_df['N225'].pct_change(1)
features['N225_ret5d'] = close_df['N225'].pct_change(5)

for window in (5, 25, 75):
    ma = close_df['N225'].rolling(window=window).mean()
    features[f'N225_ma_dev_{window}'] = (close_df['N225'] - ma) / ma

delta = close_df['N225'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
features['N225_RSI14'] = 100 - (100 / (1 + (gain / loss)))

ma20 = close_df['N225'].rolling(window=20).mean()
std20 = close_df['N225'].rolling(window=20).std()
features['N225_BB_pos'] = (close_df['N225'] - ma20) / (2 * std20)

tr = pd.concat([
    n225_high - n225_low,
    (n225_high - close_df['N225'].shift(1)).abs(),
    (n225_low - close_df['N225'].shift(1)).abs()
], axis=1).max(axis=1)
atr14 = tr.rolling(window=14).mean()

target = (close_df['N225'].shift(-1) > close_df['N225']).astype(int)
dataset = features.copy()
dataset['Target'] = target
dataset = dataset.dropna()

latest_features = features.iloc[[-1]]
latest_date = features.index[-1].strftime('%Y-%m-%d')
latest_close = float(close_df['N225'].iloc[-1])
latest_atr = float(atr14.iloc[-1])

train_data = dataset.iloc[:-1]
split_idx = int(len(train_data) * 0.8)
train_df = train_data.iloc[:split_idx]
test_df = train_data.iloc[split_idx:]

X_train, y_train = train_df.drop(columns=['Target']), train_df['Target']
X_test, y_test = test_df.drop(columns=['Target']), test_df['Target']

model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.03, max_depth=4, num_leaves=15, random_state=42, verbose=-1)
model.fit(X_train, y_train)

preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]
acc = float(accuracy_score(y_test, preds))
high_conf_mask = (probs >= 0.60) | (probs <= 0.40)
high_conf_acc = float(accuracy_score(y_test[high_conf_mask], preds[high_conf_mask])) if high_conf_mask.sum() > 0 else acc

next_prob = float(model.predict_proba(latest_features)[0][1])
bias = (next_prob - 0.5) * 1.2
expected_center = latest_close * (1 + bias * 0.015)
range_low = round(expected_center - latest_atr * 0.65, -1)
range_high = round(expected_center + latest_atr * 0.65, -1)

importances = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
top_factors = []
for feat in importances.head(5).index:
    val = float(latest_features[feat].iloc[0])
    top_factors.append({
        'key': feat,
        'label': feature_labels.get(feat, feat),
        'importance': int(importances[feat]),
        'value_pct': round(val * 100, 2) if 'RSI' not in feat and 'BB' not in feat else round(val, 2)
    })

recent_test = test_df.tail(30)
recent_probs = model.predict_proba(recent_test.drop(columns=['Target']))[:, 1]
history = []
for idx, (date, row) in enumerate(recent_test.iterrows()):
    p = float(recent_probs[idx])
    actual = int(row['Target'])
    pred_dir = 1 if p >= 0.5 else 0
    history.append({
        'date': date.strftime('%m/%d'),
        'close': round(float(close_df.loc[date, 'N225']), 0),
        'prob': round(p * 100, 1),
        'hit': bool(pred_dir == actual)
    })

def generate_ai_comment(prob, factors, close_price, r_low, r_high):
    api_key = os.environ.get('GEMINI_API_KEY')
    factor_text = ", ".join([f"{f['label']}: {f['value_pct']}%" for f in factors])
    if not api_key:
        direction = "強気（上昇優位）" if prob >= 0.6 else ("弱気（下落警戒）" if prob <= 0.4 else "中立（方向感模索）")
        return f"現在の市場データに基づくAI判定は「{direction}」です。特に{factors[0]['label']}（{factors[0]['value_pct']}%）や{factors[1]['label']}（{factors[1]['value_pct']}%）の動きが意識されやすく、{int(r_low):,}円〜{int(r_high):,}円のレンジ推移を想定しています。"

    prompt = (
        f"あなたはプロの日本株マーケットアナリストです。以下の機械学習モデルの予測結果をもとに、"
        f"投資家向けの簡潔な本日の日経平均見通しを120文字以内の日本語で作成してください。\n"
        f"・基準終値: {close_price:,.0f}円 / 上昇確率: {prob*100:.1f}% / 予想レンジ: {r_low:,.0f}〜{r_high:,.0f}円\n"
        f"・注目指標: {factor_text}"
    )
    url = f"https://googleapis.com{api_key}"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode('utf-8')
    req = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=15) as res:
            data = json.loads(res.read().decode('utf-8'))
            return data['candidates'][0]['content']['parts'][0]['text'].strip()
    except Exception:
        return "主要指標の変動をもとに算出しています。米国市場や為替の急変にご注意ください。"

ai_comment = generate_ai_comment(next_prob, top_factors, latest_close, range_low, range_high)

jst = timezone(timedelta(hours=9))
output_data = {
    'updated_at': datetime.now(jst).strftime('%Y-%m-%d %H:%M JST'),
    'base_date': latest_date,
    'latest_close': round(latest_close, 2),
    'prediction': {
        'up_probability': round(next_prob * 100, 1),
        'range_low': int(range_low),
        'range_high': int(range_high),
        'signal': 'BULL' if next_prob >= 0.6 else ('BEAR' if next_prob <= 0.4 else 'NEUTRAL'),
        'ai_comment': ai_comment
    },
    'metrics': {
        'overall_accuracy': round(acc * 100, 2),
        'high_conf_accuracy': round(high_conf_acc * 100, 2)
    },
    'top_factors': top_factors,
    'history': history
}

with open('prediction.json', 'w', encoding='utf-8') as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)

import json
import urllib.request
from datetime import datetime, timezone, timedelta
import yfinance as yf
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

tickers = {
    'N225': '^N225', 'SP500': '^GSPC', 'NASDAQ': '^IXIC',
    'SOX': '^SOX', 'USDJPY': 'JPY=X', 'US10Y': '^TNX', 'VIX': '^VIX'
}

raw_data = yf.download(list(tickers.values()), period='6y', progress=False)
close_df = raw_data['Close'].rename(columns={v: k for k, v in tickers.items()}).ffill().dropna()
n225_high = raw_data['High']['^N225'].reindex(close_df.index).ffill()
n225_low = raw_data['Low']['^N225'].reindex(close_df.index).ffill()

features = pd.DataFrame(index=close_df.index)
feature_labels = {
    'SOX_ret1d': 'SOX指数（半導体）前日比', 'VIX_ret1d': 'VIX指数（恐怖指数）前日比',
    'SP500_ret1d': 'S&P500 前日比', 'US10Y_ret1d': '米10年債利回り 前日比',
    'NASDAQ_ret1d': 'NASDAQ 前日比', 'USDJPY_ret1d': 'ドル円為替 前日比',
    'N225_ret1d': '日経平均 前日比', 'N225_ma_dev_5': '日経平均 5日移動平均乖離率',
    'N225_ma_dev_25': '日経平均 25日移動平均乖離率', 'N225_ma_dev_75': '日経平均 75日移動平均乖離率',
    'N225_RSI14': '日経平均 RSI(14日)', 'N225_BB_pos': 'ボリンジャーバンド位置'
}

for col in ('SP500', 'NASDAQ', 'SOX', 'USDJPY', 'US10Y', 'VIX'):
    features[f'{col}_ret1d'] = close_df[col].pct_change(1)
    features[f'{col}_ret5d'] = close_df[col].pct_change(5)

features['N225_ret1d'] = close_df['N225'].pct_change(1)
features['N225_ret5d'] = close_df['N225'].pct_change(5)

for window in (5, 25, 75):
    ma = close_df['N225'].rolling(window=window).mean()
    features[f'N225_ma_dev_{window}'] = (close_df['N225'] - ma) / ma

delta = close_df['N225'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
features['N225_RSI14'] = 100 - (100 / (1 + (gain / loss)))

ma20 = close_df['N225'].rolling(window=20).mean()
std20 = close_df['N225'].rolling(window=20).std()
features['N225_BB_pos'] = (close_df['N225'] - ma20) / (2 * std20)

tr = pd.concat([
    n225_high - n225_low,
    (n225_high - close_df['N225'].shift(1)).abs(),
    (n225_low - close_df['N225'].shift(1)).abs()
], axis=1).max(axis=1)
atr14 = tr.rolling(window=14).mean()

target = (close_df['N225'].shift(-1) > close_df['N225']).astype(int)
dataset = features.copy()
dataset['Target'] = target
dataset = dataset.dropna()

latest_features = features.iloc[[-1]]
latest_date = features.index[-1].strftime('%Y-%m-%d')
latest_close = float(close_df['N225'].iloc[-1])
latest_atr = float(atr14.iloc[-1])

train_data = dataset.iloc[:-1]
split_idx = int(len(train_data) * 0.8)
train_df = train_data.iloc[:split_idx]
test_df = train_data.iloc[split_idx:]

X_train, y_train = train_df.drop(columns=['Target']), train_df['Target']
X_test, y_test = test_df.drop(columns=['Target']), test_df['Target']

model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.03, max_depth=4, num_leaves=15, random_state=42, verbose=-1)
model.fit(X_train, y_train)

preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]
acc = float(accuracy_score(y_test, preds))
high_conf_mask = (probs >= 0.60) | (probs <= 0.40)
high_conf_acc = float(accuracy_score(y_test[high_conf_mask], preds[high_conf_mask])) if high_conf_mask.sum() > 0 else acc

next_prob = float(model.predict_proba(latest_features)[0][1])
bias = (next_prob - 0.5) * 1.2
expected_center = latest_close * (1 + bias * 0.015)
range_low = round(expected_center - latest_atr * 0.65, -1)
range_high = round(expected_center + latest_atr * 0.65, -1)

importances = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
top_factors = []
for feat in importances.head(5).index:
    val = float(latest_features[feat].iloc[0])
    top_factors.append({
        'key': feat,
        'label': feature_labels.get(feat, feat),
        'importance': int(importances[feat]),
        'value_pct': round(val * 100, 2) if 'RSI' not in feat and 'BB' not in feat else round(val, 2)
    })

recent_test = test_df.tail(30)
recent_probs = model.predict_proba(recent_test.drop(columns=['Target']))[:, 1]
history = []
for idx, (date, row) in enumerate(recent_test.iterrows()):
    p = float(recent_probs[idx])
    actual = int(row['Target'])
    pred_dir = 1 if p >= 0.5 else 0
    history.append({
        'date': date.strftime('%m/%d'),
        'close': round(float(close_df.loc[date, 'N225']), 0),
        'prob': round(p * 100, 1),
        'hit': bool(pred_dir == actual)
    })

def generate_ai_comment(prob, factors, close_price, r_low, r_high):
    api_key = os.environ.get('GEMINI_API_KEY')
    factor_text = ", ".join([f"{f['label']}: {f['value_pct']}%" for f in factors])
    if not api_key:
        direction = "強気（上昇優位）" if prob >= 0.6 else ("弱気（下落警戒）" if prob <= 0.4 else "中立（方向感模索）")
        return f"現在の市場データに基づくAI判定は「{direction}」です。特に{factors[0]['label']}（{factors[0]['value_pct']}%）や{factors[1]['label']}（{factors[1]['value_pct']}%）の動きが意識されやすく、{int(r_low):,}円〜{int(r_high):,}円のレンジ推移を想定しています。"

    prompt = (
        f"あなたはプロの日本株マーケットアナリストです。以下の機械学習モデルの予測結果をもとに、"
        f"投資家向けの簡潔な本日の日経平均見通しを120文字以内の日本語で作成してください。\n"
        f"・基準終値: {close_price:,.0f}円 / 上昇確率: {prob*100:.1f}% / 予想レンジ: {r_low:,.0f}〜{r_high:,.0f}円\n"
        f"・注目指標: {factor_text}"
    )
    url = f"https://googleapis.com{api_key}"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode('utf-8')
    req = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=15) as res:
            data = json.loads(res.read().decode('utf-8'))
            return data['candidates'][0]['content']['parts'][0]['text'].strip()
    except Exception:
        return "主要指標の変動をもとに算出しています。米国市場や為替の急変にご注意ください。"

ai_comment = generate_ai_comment(next_prob, top_factors, latest_close, range_low, range_high)

jst = timezone(timedelta(hours=9))
output_data = {
    'updated_at': datetime.now(jst).strftime('%Y-%m-%d %H:%M JST'),
    'base_date': latest_date,
    'latest_close': round(latest_close, 2),
    'prediction': {
        'up_probability': round(next_prob * 100, 1),
        'range_low': int(range_low),
        'range_high': int(range_high),
        'signal': 'BULL' if next_prob >= 0.6 else ('BEAR' if next_prob <= 0.4 else 'NEUTRAL'),
        'ai_comment': ai_comment
    },
    'metrics': {
        'overall_accuracy': round(acc * 100, 2),
        'high_conf_accuracy': round(high_conf_acc * 100, 2)
    },
    'top_factors': top_factors,
    'history': history
}

with open('prediction.json', 'w', encoding='utf-8') as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)

import json
import urllib.request
from datetime import datetime, timezone, timedelta
import yfinance as yf
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

tickers = {
    'N225': '^N225', 'SP500': '^GSPC', 'NASDAQ': '^IXIC',
    'SOX': '^SOX', 'USDJPY': 'JPY=X', 'US10Y': '^TNX', 'VIX': '^VIX'
}

raw_data = yf.download(list(tickers.values()), period='6y', progress=False)
close_df = raw_data['Close'].rename(columns={v: k for k, v in tickers.items()}).ffill().dropna()
n225_high = raw_data['High']['^N225'].reindex(close_df.index).ffill()
n225_low = raw_data['Low']['^N225'].reindex(close_df.index).ffill()

features = pd.DataFrame(index=close_df.index)
feature_labels = {
    'SOX_ret1d': 'SOX指数（半導体）前日比', 'VIX_ret1d': 'VIX指数（恐怖指数）前日比',
    'SP500_ret1d': 'S&P500 前日比', 'US10Y_ret1d': '米10年債利回り 前日比',
    'NASDAQ_ret1d': 'NASDAQ 前日比', 'USDJPY_ret1d': 'ドル円為替 前日比',
    'N225_ret1d': '日経平均 前日比', 'N225_ma_dev_5': '日経平均 5日移動平均乖離率',
    'N225_ma_dev_25': '日経平均 25日移動平均乖離率', 'N225_ma_dev_75': '日経平均 75日移動平均乖離率',
    'N225_RSI14': '日経平均 RSI(14日)', 'N225_BB_pos': 'ボリンジャーバンド位置'
}

for col in ('SP500', 'NASDAQ', 'SOX', 'USDJPY', 'US10Y', 'VIX'):
    features[f'{col}_ret1d'] = close_df[col].pct_change(1)
    features[f'{col}_ret5d'] = close_df[col].pct_change(5)

features['N225_ret1d'] = close_df['N225'].pct_change(1)
features['N225_ret5d'] = close_df['N225'].pct_change(5)

for window in (5, 25, 75):
    ma = close_df['N225'].rolling(window=window).mean()
    features[f'N225_ma_dev_{window}'] = (close_df['N225'] - ma) / ma

delta = close_df['N225'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
features['N225_RSI14'] = 100 - (100 / (1 + (gain / loss)))

ma20 = close_df['N225'].rolling(window=20).mean()
std20 = close_df['N225'].rolling(window=20).std()
features['N225_BB_pos'] = (close_df['N225'] - ma20) / (2 * std20)

tr = pd.concat([
    n225_high - n225_low,
    (n225_high - close_df['N225'].shift(1)).abs(),
    (n225_low - close_df['N225'].shift(1)).abs()
], axis=1).max(axis=1)
atr14 = tr.rolling(window=14).mean()

target = (close_df['N225'].shift(-1) > close_df['N225']).astype(int)
dataset = features.copy()
dataset['Target'] = target
dataset = dataset.dropna()

latest_features = features.iloc[[-1]]
latest_date = features.index[-1].strftime('%Y-%m-%d')
latest_close = float(close_df['N225'].iloc[-1])
latest_atr = float(atr14.iloc[-1])

train_data = dataset.iloc[:-1]
split_idx = int(len(train_data) * 0.8)
train_df = train_data.iloc[:split_idx]
test_df = train_data.iloc[split_idx:]

X_train, y_train = train_df.drop(columns=['Target']), train_df['Target']
X_test, y_test = test_df.drop(columns=['Target']), test_df['Target']

model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.03, max_depth=4, num_leaves=15, random_state=42, verbose=-1)
model.fit(X_train, y_train)

preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]
acc = float(accuracy_score(y_test, preds))
high_conf_mask = (probs >= 0.60) | (probs <= 0.40)
high_conf_acc = float(accuracy_score(y_test[high_conf_mask], preds[high_conf_mask])) if high_conf_mask.sum() > 0 else acc

next_prob = float(model.predict_proba(latest_features)[0][1])
bias = (next_prob - 0.5) * 1.2
expected_center = latest_close * (1 + bias * 0.015)
range_low = round(expected_center - latest_atr * 0.65, -1)
range_high = round(expected_center + latest_atr * 0.65, -1)

importances = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
top_factors = []
for feat in importances.head(5).index:
    val = float(latest_features[feat].iloc[0])
    top_factors.append({
        'key': feat,
        'label': feature_labels.get(feat, feat),
        'importance': int(importances[feat]),
        'value_pct': round(val * 100, 2) if 'RSI' not in feat and 'BB' not in feat else round(val, 2)
    })

recent_test = test_df.tail(30)
recent_probs = model.predict_proba(recent_test.drop(columns=['Target']))[:, 1]
history = []
for idx, (date, row) in enumerate(recent_test.iterrows()):
    p = float(recent_probs[idx])
    actual = int(row['Target'])
    pred_dir = 1 if p >= 0.5 else 0
    history.append({
        'date': date.strftime('%m/%d'),
        'close': round(float(close_df.loc[date, 'N225']), 0),
        'prob': round(p * 100, 1),
        'hit': bool(pred_dir == actual)
    })

def generate_ai_comment(prob, factors, close_price, r_low, r_high):
    api_key = os.environ.get('GEMINI_API_KEY')
    factor_text = ", ".join([f"{f['label']}: {f['value_pct']}%" for f in factors])
    if not api_key:
        direction = "強気（上昇優位）" if prob >= 0.6 else ("弱気（下落警戒）" if prob <= 0.4 else "中立（方向感模索）")
        return f"現在の市場データに基づくAI判定は「{direction}」です。特に{factors[0]['label']}（{factors[0]['value_pct']}%）や{factors[1]['label']}（{factors[1]['value_pct']}%）の動きが意識されやすく、{int(r_low):,}円〜{int(r_high):,}円のレンジ推移を想定しています。"

    prompt = (
        f"あなたはプロの日本株マーケットアナリストです。以下の機械学習モデルの予測結果をもとに、"
        f"投資家向けの簡潔な本日の日経平均見通しを120文字以内の日本語で作成してください。\n"
        f"・基準終値: {close_price:,.0f}円 / 上昇確率: {prob*100:.1f}% / 予想レンジ: {r_low:,.0f}〜{r_high:,.0f}円\n"
        f"・注目指標: {factor_text}"
    )
    url = f"https://googleapis.com{api_key}"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode('utf-8')
    req = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=15) as res:
            data = json.loads(res.read().decode('utf-8'))
            return data['candidates'][0]['content']['parts'][0]['text'].strip()
    except Exception:
        return "主要指標の変動をもとに算出しています。米国市場や為替の急変にご注意ください。"

ai_comment = generate_ai_comment(next_prob, top_factors, latest_close, range_low, range_high)

jst = timezone(timedelta(hours=9))
output_data = {
    'updated_at': datetime.now(jst).strftime('%Y-%m-%d %H:%M JST'),
    'base_date': latest_date,
    'latest_close': round(latest_close, 2),
    'prediction': {
        'up_probability': round(next_prob * 100, 1),
        'range_low': int(range_low),
        'range_high': int(range_high),
        'signal': 'BULL' if next_prob >= 0.6 else ('BEAR' if next_prob <= 0.4 else 'NEUTRAL'),
        'ai_comment': ai_comment
    },
    'metrics': {
        'overall_accuracy': round(acc * 100, 2),
        'high_conf_accuracy': round(high_conf_acc * 100, 2)
    },
    'top_factors': top_factors,
    'history': history
}

with open('prediction.json', 'w', encoding='utf-8') as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)
