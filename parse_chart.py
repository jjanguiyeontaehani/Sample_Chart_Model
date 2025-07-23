import requests
import pandas as pd
import time
import os

API_KEY = os.getenv('FINNHUB_API_KEY')
symbol = 'AAPL'
resolution = 'D'  # 1, 5, 15, 30, 60, D, W, M

from_date = '2020-01-01'
to_date = '2025-07-01'
from_ts = int(time.mktime(time.strptime(from_date, '%Y-%m-%d')))
to_ts = int(time.mktime(time.strptime(to_date, '%Y-%m-%d')))

# Finnhub API URL
url = f'https://finnhub.io/api/v1/stock/candle?symbol={symbol}&resolution={resolution}&from={from_ts}&to={to_ts}&token={API_KEY}'
print("Request URL:", url)

response = requests.get(url)
data = response.json()

if data.get("s") != "ok":
    print("데이터를 가져오지 못했습니다:", data)
else:
    df = pd.DataFrame({
        'timestamp': pd.to_datetime(data['t'], unit='s'),
        'open': data['o'],
        'high': data['h'],
        'low': data['l'],
        'close': data['c'],
        'volume': data['v']
    })
    df.set_index('timestamp', inplace=True)
    df.to_csv(f'{symbol}_finnhub.csv')
    print(f"{symbol}_finnhub.csv 파일로 저장 완료!")
    print(df.head())
