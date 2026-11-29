## Calculate Return

def cal_return(data,st_dt,en_dt):

    stock_ip=yf.Ticker(data)
    stock_op=stock_ip.history(start=st_dt,end=en_dt)
    fst=stock_op['Close'].iloc[0]
    lst=stock_op['Close'].iloc[-1]
    print((lst/fst-1)*100)
