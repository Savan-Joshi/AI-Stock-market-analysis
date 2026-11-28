
import os
import yfinance as yf
import pandas as pd
import requests

from google import genai
from google.genai import types


# ==========================================
# 1. STOCK DATA
# ==========================================

def get_stock_data(ticker: str, period: str = "6mo"):
    """
    Get stock price information using yfinance.
    """

    df = yf.download(
        ticker,
        period=period,
        progress=False,
        auto_adjust=False
    )

    if df.empty:
        return {
            "error": f"No stock data found for {ticker}"
        }

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna()

    return {
        "ticker": ticker,
        "period": period,
        "latest_close": round(float(df["Close"].iloc[-1]), 2),
        "highest_price": round(float(df["High"].max()), 2),
        "lowest_price": round(float(df["Low"].min()), 2),
        "average_volume": int(df["Volume"].mean()),
        "data_points": len(df)
    }


# ==========================================
# 2. RETURNS
# ==========================================

def calculate_returns(ticker: str, period: str = "6mo"):
    """
    Calculate stock return over a selected period.
    """

    df = yf.download(
        ticker,
        period=period,
        progress=False,
        auto_adjust=False
    )

    if df.empty:
        return {
            "error": f"No data found for {ticker}"
        }

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna()

    start_price = float(df["Close"].iloc[0])
    end_price = float(df["Close"].iloc[-1])

    returns = ((end_price - start_price) / start_price) * 100

    return {
        "ticker": ticker,
        "start_price": round(start_price, 2),
        "end_price": round(end_price, 2),
        "return_percent": round(returns, 2)
    }


# ==========================================
# 3. RSI
# ==========================================

def calculate_rsi(ticker: str, period: str = "6mo"):
    """
    Calculate 14-day RSI.
    """

    df = yf.download(
        ticker,
        period=period,
        progress=False,
        auto_adjust=False
    )

    if df.empty:
        return {
            "error": f"No data found for {ticker}"
        }

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df["Close"].dropna()

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss

    rsi = 100 - (100 / (1 + rs))

    latest_rsi = rsi.iloc[-1]

    if pd.isna(latest_rsi):
        return {
            "ticker": ticker,
            "rsi": None,
            "message": "Not enough data to calculate RSI."
        }

    return {
        "ticker": ticker,
        "rsi": round(float(latest_rsi), 2)
    }


# ==========================================
# 4. MOVING AVERAGES
# ==========================================

def calculate_moving_average(ticker: str, period: str = "6mo"):
    """
    Calculate 20-day and 50-day moving averages.
    """

    df = yf.download(
        ticker,
        period=period,
        progress=False,
        auto_adjust=False
    )

    if df.empty:
        return {
            "error": f"No data found for {ticker}"
        }

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df["Close"].dropna()

    ma20 = close.rolling(20).mean()
    ma50 = close.rolling(50).mean()

    return {
        "ticker": ticker,
        "latest_close": round(float(close.iloc[-1]), 2),
        "ma20": round(float(ma20.iloc[-1]), 2) if not pd.isna(ma20.iloc[-1]) else None,
        "ma50": round(float(ma50.iloc[-1]), 2) if not pd.isna(ma50.iloc[-1]) else None
    }


# ==========================================
# 5. STOCK NEWS
# ==========================================

def search_stock_news(stock: str):
    """
    Search recent news related to a stock/company.
    """

    api_key = os.getenv("NEWS_API_KEY")

    if not api_key:
        return {
            "error": "NEWS_API_KEY is not set."
        }

    query = (
        f'"{stock}" AND '
        f'(stock OR shares OR earnings OR revenue OR profit OR '
        f'investment OR market OR NSE OR BSE)'
    )

    url = ""

    params = {
        "q": query,
        "sortBy": "publishedAt",
        "language": "en",
        "pageSize": 10,
        "apiKey": api_key
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        if response.status_code != 200:
            return {
                "error": f"NewsAPI error: {response.status_code}"
            }

        data = response.json()

        news = []

        for article in data.get("articles", []):

            title = article.get("title") or ""
            description = article.get("description") or ""

            text = (
                title + " " + description
            ).lower()

            # Make sure stock/company name appears
            if stock.lower() in text:

                news.append({
                    "title": title,
                    "description": description,
                    "source": article.get("source", {}).get("name"),
                    "published": article.get("publishedAt"),
                    "url": article.get("url")
                })

        if not news:
            return {
                "message": f"No relevant news found for {stock}."
            }

        return {
            "stock": stock,
            "articles": news
        }

    except requests.RequestException as e:

        return {
            "error": f"News request failed: {str(e)}"
        }


# ==========================================
# 6. GEMINI CLIENT
# ==========================================

client = genai.Client()


# ==========================================
# 7. GEMINI CHAT + TOOLS
# ==========================================

chat = client.chats.create(

    model="",

    config=types.GenerateContentConfig(

        tools=[
            get_stock_data,
            calculate_returns,
            calculate_rsi,
            calculate_moving_average,
            search_stock_news
        ],

        system_instruction="""
You are a stock analysis assistant.

You have access to Python tools for stock market data and news.

Available tools:

1. get_stock_data()
   Gets basic stock price information.

2. calculate_returns()
   Calculates stock performance over a period.

3. calculate_rsi()
   Calculates 14-day RSI.

4. calculate_moving_average()
   Calculates 20-day and 50-day moving averages.

5. search_stock_news()
   Searches recent news related to a company or stock.

When the user asks for stock analysis:

- Identify the stock ticker or company.
- Use the appropriate tools.
- Use multiple tools when necessary.
- If the user asks about recent news, use search_stock_news().
- Do not invent stock data.
- Do not invent news.
- Clearly distinguish factual data from interpretation.
- Include news titles and sources when news is requested.
- Include article URLs when useful.
- Do not present the analysis as guaranteed financial advice.

For technical analysis, explain RSI and moving averages clearly.
"""
    )
)


# ==========================================
# 8. RUN AGENT
# ==========================================

print("=" * 60)
print("          GEMINI STOCK ANALYSIS AGENT")
print("=" * 60)

print("\nExamples:")
print("Analyze TCS.NS")
print("Analyze RELIANCE.NS")
print("Calculate RSI for INFY.NS")
print("What is the recent news about TCS?")
print("Analyze TCS.NS including recent news")

print("\nType 'exit' to stop.\n")


while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Agent stopped.")
        break

    try:

        response = chat.send_message(
            message=user_input
        )

        print("\nAgent:")
        print(response.text)
        print()

    except Exception as e:

        print("\nError:")
        print(e)
        print()

