import yfinance as yf
## Get stock data like high low


def get_stock_data(data,st_dt,en_dt):
    stock=yf.Ticker(data)

    data_op=stock.history(start=st_dt,end=en_dt)

    print(data_op)
get_stock_data('BSE.NS','2026-08-01','2026-09-01')