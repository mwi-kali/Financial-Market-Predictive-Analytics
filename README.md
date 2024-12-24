# Financial Market Predictive Analytics

Welcome to the **Financial Market Predictive Analytics** project! This repository showcases the implementation of various predictive modeling and reinforcement learning techniques to analyze and act on financial market trends. Whether you're a data scientist, trader, or just curious about AI-driven financial analytics, this project is packed with insights.

## Table of Contents
- [About the Project](#about-the-project)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [How It Works](#how-it-works)
- [Visualization](#visualization)
- [Conclusion & Future Work](#conclusion--future-work)

## About the Project

This repository combines traditional time series forecasting techniques and cutting-edge reinforcement learning to analyze and predict financial market movements. Focusing on NVIDIA Corporation (NVDA) stock data, the project explores:

1. **Time Series Models**
   - **ARIMA** for linear trends.
   - **LSTM** for capturing non-linear dependencies.
   - **Prophet** for seasonal and trend-based analysis.

2. **Reinforcement Learning Agents**
   - Agents like DQN, PPO, SAC, TD3, DDPG, and TRPO interact with a simulated trading environment to learn optimal strategies.

3. **Ensemble Techniques**
   - Combining multiple reinforcement learning models into a single decision-making entity for enhanced performance.

## Key Features

- **Predictive Analytics** 

    Develops models for forecasting stock prices using historical data and advanced features.

- **Custom Trading Environment** 

    Implements an OpenAI Gym-compliant environment to simulate trading.

- **Ensemble Learning** 

    Aggregates RL agents' predictions to balance strengths and mitigate individual weaknesses.

- **Hyperparameter Tuning** 

    Employs systematic optimization for model parameters.

- **Performance Evaluation** 

    Evaluates models using metrics like Sharpe Ratio, MSE, and MAE.

## Project Structure

Here's what you’ll find:

1. **Financial Market Predictive Analytics.ipynb**
   - Explores ARIMA, LSTM, and Prophet models for NVIDIA stock price predictions.
2. **Financial Market Predictive Analytics Using Reinforcement Learning.ipynb**
   - Develops RL trading agents using algorithms like DQN, PPO, and SAC.
3. **Financial Market Predictive Analytics Using Reinforcement Learning Plus Ensemble Model.ipynb**
   - Combines individual RL agents into a cohesive ensemble strategy for robust trading.

## Getting Started

### Prerequisites

Ensure you have the following:

- [Python 3.7+](https://www.python.org/downloads/)
- [pip](https://pip.pypa.io/en/stable/installation/)
- [Jupyter Notebook](https://jupyter.org/)

### Installation

1. **Clone the Repository**

   ```bash
   git clone https://github.com/your-username/financial-market-predictive-analytics.git
   cd financial-market-predictive-analytics
   ```

2. **Create a Virtual Environment**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use venv\Scripts\activate
   ```

3. **Install Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Notebooks**

   Use Jupyter Notebook or upload to Google Colab to start exploring the models.

## How It Works

### Predictive Models

- **ARIMA** 

    Models linear trends using auto-regression, differencing, and moving averages.

- **LSTM** 

    A deep learning approach that captures long-term dependencies in sequential data.

- **Prophet** 

    Useful for trend and seasonality modeling, even in volatile financial data.

### Reinforcement Learning

- Develops trading agents using algorithms like DQN, PPO, SAC, and TD3.
- Simulates trading using a custom environment that evaluates agents' decisions.
- Focuses on metrics like cumulative return and drawdown to assess performance.

### Ensemble Learning

- Aggregates predictions from multiple RL agents using majority voting.
- Balances risk and reward by leveraging the strengths of each model.


## Visualization

- **Price Predictions**
  - Visual comparisons of actual vs. predicted prices for ARIMA, LSTM, and Prophet.
- **Trading Actions**
  - Graphs showcasing buy/sell/hold decisions for RL agents.
- **Portfolio Performance**
  - Net worth progression over time for each model.

## Conclusion & Future Work

This project highlights the strengths and limitations of various predictive and reinforcement learning models:

- **ARIMA** struggles with non-linear volatility.
- **LSTM** excels in handling complex dependencies.
- **Prophet** identifies broad trends but lacks adaptability to rapid changes.
- **Ensemble RL** offers stability by combining diverse agents.

### Future Directions

1. **Feature Engineering** 

    Incorporate sentiment analysis and macroeconomic data.
    
2. **Advanced Architectures** 

    Explore Transformers for sequence modeling.

3. **Broader Testing** 

    Evaluate models on different stocks and market conditions.

4. **Real-Time Deployment** 

    Develop a pipeline for real-time predictions and trading.

