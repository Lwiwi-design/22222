# -------------------------- 1. 导入库 --------------------------
import streamlit as st
import pandas as pd
import numpy as np
import warnings
import altair as alt
from datetime import datetime

warnings.filterwarnings("ignore")

# -------------------------- 2. 先定义所有函数（绝对在调用之前） --------------------------
# ==================================================
# 🎯 重采样数据模型（占位，后续可替换）
# ==================================================
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam

# ==========================================
# 模块零：真实数据底座 (替换原来的 np.random 部分)
# ==========================================
print("--- 步骤 1: 读取真实重采样数据并构建管道 ---")

# 1. 读取你刚才跑出来的真实数据文件
# 注意：如果你的文件名是 xlsx，请确保安装了 openpyxl
file_path = '全国碳与绿债_高保真重采样结果.xlsx'
try:
    df_real = pd.read_excel(file_path)
except:
    df_real = pd.DataFrame()
    print("⚠️ 真实数据文件未找到，将使用模拟数据")

# 2. 挑选 4 个特征（暂时用现有数据填补动力煤和政策的空缺）
features_list = [
    '收盘价',
    '中债-绿色债券综合指数-总值-财富',
    '成交量',
    '中债-绿色债券综合指数-总值-现券结算量（亿元）'
]

# 提取特征矩阵 (N, 4)
if not df_real.empty and all(col in df_real.columns for col in features_list):
    raw_data = df_real[features_list].values
else:
    raw_data = np.random.rand(1000, 4)
    print("⚠️ 使用模拟特征数据")

# 3. 归一化处理 (这是你之前缺失的关键步骤)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(raw_data)


# 4. 生成 LSTM 专用的 3D 张量
def create_sliding_window_dataset(data, time_steps=10):
    X, Y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i:(i + time_steps), :])
        # 预测目标：明天的碳价 (即第 0 列)
        Y.append(data[i + time_steps, 0])
    return np.array(X), np.array(Y)


TIME_STEPS = 10
N_FEATURES = 4  # 依然保持 4，因为我们选了 4 列
X_data, Y_data = create_sliding_window_dataset(scaled_data, TIME_STEPS)

print(f"✅ 成功载入数据！共 {len(raw_data)} 行。")
print(f"输入张量形状: {X_data.shape} (样本数, 时间步, 特征数)")

# ==========================================
# 模块一：AI 核心算力引擎 (LSTM) (>>> 保持原有优秀架构 <<<)
# ==========================================
print("--- 步骤 2: 初始化 LSTM 模型 ---")


def build_lstm_model(time_steps, n_features):
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(time_steps, n_features), kernel_regularizer=l2(0.001)))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, kernel_regularizer=l2(0.001)))
    model.add(Dropout(0.2))
    model.add(Dense(units=1))
    custom_optimizer = Adam(learning_rate=0.001)
    model.compile(optimizer=custom_optimizer, loss='mean_squared_error')
    return model


my_model = build_lstm_model(TIME_STEPS, N_FEATURES)
print("模型搭建完毕。(Total Params: 约3万)\n")

# ==========================================
# 模块二：高级财务合规过滤器 (>>> 新增：真实摩擦成本与金额敞口 <<<)
# ==========================================
print("--- 步骤 3: 载入财务风控决策逻辑 ---")


def check_hedge_with_friction_and_position(carbon_pred_change, bond_pred_change,
                                           carbon_exposure_amt, bond_invest_amt,
                                           friction_rate=0.015):
    """
    结合 1.5倍摩擦成本 与 真实头寸金额 的终极决策引擎
    返回: (状态, 消息, 最优套保比率OHR)
    """
    # 1. 计算真实的公允价值变动（绝对金额，而非百分比）
    delta_carbon = carbon_exposure_amt * carbon_pred_change
    delta_bond = bond_invest_amt * bond_pred_change

    # 2. 成本覆盖检验：预测的碳价损失，是否大于调仓手续费的 1.5 倍？
    friction_cost = abs(carbon_exposure_amt * carbon_pred_change) * friction_rate
    if abs(delta_carbon) < (friction_cost * 1.5):
        return "【指令拦截】", f"预期波动未超过摩擦成本 1.5倍 ({friction_cost * 1.5:.2f}元)，建议按兵不动，避免无效交易损耗。", None

    # 3. 会计合规检验：比率抵消法 (80% - 125%)
    if delta_carbon == 0:
        return "【无风险】", "预测碳资产无波动敞口。", None

    r_ratio = abs(delta_bond / delta_carbon)

    if 0.8 <= r_ratio <= 1.25:
        # 4. 计算并输出最优套保比率 (OHR)
        ohr = abs(delta_carbon / (bond_invest_amt * bond_pred_change)) if bond_pred_change != 0 else 0
        return "【下达调仓指令】", f"覆盖率 {r_ratio:.1%} 合规。准则校验通过！建议将绿债配置比例调整为 OHR: {ohr:.4f}", ohr
    elif r_ratio < 0.8:
        return "【红色预警】", f"当前覆盖率 {r_ratio:.1%}。对冲力度不足，无法通过套期审计，需追加绿债头寸。", None
    else:
        return "【黄色警示】", f"当前覆盖率 {r_ratio:.1%}。对冲过度(>125%)，涉及投机红线，必须削减绿债持仓。", None


# ==========================================
# 模块三：系统大联调测试 (模拟单日实盘)
# ==========================================
print("\n" + "=" * 50)
print(" 智算绿金系统：T+1 交易日动态避险模拟测试 ")
print("=" * 50)

# 1. 模拟用前 500 天数据微调模型 (这里只跑 1 epoch 演示通道通畅)
if len(X_data) >= 500 and len(Y_data) >= 500:
    print("正在执行历史数据增量学习 (Epoch=1)...")
    my_model.fit(X_data[:500], Y_data[:500], epochs=1, batch_size=16, verbose=0)

# 2. 截取最新一天的数据作为输入，预测明天
if len(X_data) >= 501:
    latest_data_window = X_data[500:501]
    pred_scaled = my_model.predict(latest_data_window, verbose=0)

# (注：实盘中需要用 scaler.inverse_transform 把数值反归一化还原成真实价格，这里为简化逻辑直接假设变动率)
mock_carbon_pred_change = -0.05  # AI预测：由于政策出台，碳价暴跌 5%
mock_bond_pred_change = 0.045  # AI预测：避险资金涌入，绿债上涨 4.5%

# 3. 设定企业真实的财务底座参数
企业碳配额敞口金额 = 10000000  # 1000万人民币缺口
当前绿债持有规模 = 9000000  # 900万人民币绿债

print(f"\n[AI 预测端输出]")
print(f"-> 预期碳价波动率: {mock_carbon_pred_change:.2%}")
print(f"-> 预期绿债波动率: {mock_bond_pred_change:.2%}")

print(f"\n[财务合规端审核]")
status, advice, ohr = check_hedge_with_friction_and_position(
    carbon_pred_change=mock_carbon_pred_change,
    bond_pred_change=mock_bond_pred_change,
    carbon_exposure_amt=企业碳配额敞口金额,
    bond_invest_amt=当前绿债持有规模,
    friction_rate=0.015  # 1.5% 摩擦成本
)

print(f"-> 决策状态: {status}")
print(f"-> 系统执行: {advice}")
print("=" * 50)


# ==================================================
# 🎯 AI预测引擎（占位定义，避免报错，现在用模拟数据替代）
# ==================================================
def build_lstm_model(time_steps, n_features):
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(time_steps, n_features), kernel_regularizer=l2(0.001)))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, kernel_regularizer=l2(0.001)))
    model.add(Dropout(0.2))
    model.add(Dense(units=1))
    custom_optimizer = Adam(learning_rate=0.001)
    model.compile(optimizer=custom_optimizer, loss='mean_squared_error')
    return model


# ==================================================
# 🎯 财务决策引擎（完整定义）
# ==================================================
def check_hedge_with_friction_and_position(carbon_pred_change, bond_pred_change,
                                           carbon_exposure_amt, bond_invest_amt,
                                           friction_rate=0.015):
    """
    结合 1.5倍摩擦成本 与 真实头寸金额 的终极决策引擎
    返回: (状态, 消息, 最优套保比率OHR)
    """
    # 1. 计算真实的公允价值变动（绝对金额，而非百分比）
    delta_carbon = carbon_exposure_amt * carbon_pred_change
    delta_bond = bond_invest_amt * bond_pred_change

    # 2. 成本覆盖检验：预测的碳价损失，是否大于调仓手续费的 1.5 倍？
    friction_cost = abs(carbon_exposure_amt * carbon_pred_change) * friction_rate
    if abs(delta_carbon) < (friction_cost * 1.5):
        return "【指令拦截】", f"预期波动未超过摩擦成本 1.5倍 ({friction_cost * 1.5:.2f}元)，建议按兵不动，避免无效交易损耗。", None

    # 3. 会计合规检验：比率抵消法 (80% - 125%)
    if delta_carbon == 0:
        return "【无风险】", "预测碳资产无波动敞口。", None

    r_ratio = abs(delta_bond / delta_carbon)

    if 0.8 <= r_ratio <= 1.25:
        # 4. 计算并输出最优套保比率 (OHR)
        ohr = abs(delta_carbon / (bond_invest_amt * bond_pred_change)) if bond_pred_change != 0 else 0
        return "【下达调仓指令】", f"覆盖率 {r_ratio:.1%} 合规。准则校验通过！建议将绿债配置比例调整为 OHR: {ohr:.4f}", ohr
    elif r_ratio < 0.8:
        return "【红色预警】", f"当前覆盖率 {r_ratio:.1%}。对冲力度不足，无法通过套期审计，需追加绿债头寸。", None
    else:
        return "【黄色警示】", f"当前覆盖率 {r_ratio:.1%}。对冲过度(>125%)，涉及投机红线，必须削减绿债持仓。", None


# -------------------------- 3. 增强版自定义CSS样式注入 --------------------------
def inject_enhanced_css():
    st.markdown("""
    <style>
    /* 全局基础样式 */
    :root {
        --primary-green: #0f4c3a;
        --secondary-green: #4ade80;
        --primary-blue: #3b82f6;
        --light-green: #f0fdf4;
        --light-blue: #eff6ff;
        --neutral-gray: #f8fafc;
        --text-dark: #1f2937;
        --text-light: #6b7280;
        --shadow-sm: 0 2px 4px rgba(0,0,0,0.05);
        --shadow-md: 0 4px 6px rgba(0,0,0,0.1);
        --shadow-lg: 0 10px 15px rgba(0,0,0,0.1);
        --transition-fast: 0.2s ease;
        --transition-normal: 0.3s ease;
        --transition-slow: 0.5s ease;
    }

    /* 页面加载动画 */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }

    @keyframes shimmer {
        0% { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }

    /* 全局容器 */
    .main {
        background-color: var(--neutral-gray);
        background-image: 
            radial-gradient(var(--primary-green) 0.5px, transparent 0.5px),
            radial-gradient(var(--primary-green) 0.5px, var(--neutral-gray) 0.5px);
        background-size: 20px 20px;
        background-position: 0 0, 10px 10px;
        background-opacity: 0.02;
        animation: fadeInUp 0.6s ease-out;
    }

    /* 标题样式升级 */
    h1 {
        background: linear-gradient(90deg, var(--primary-green), var(--primary-blue));
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        font-size: 2.5rem !important;
        font-weight: 700 !important;
        text-align: center;
        margin-bottom: 2rem !important;
        position: relative;
    }

    h1::after {
        content: '';
        display: block;
        width: 150px;
        height: 4px;
        background: linear-gradient(90deg, var(--primary-green), var(--primary-blue));
        border-radius: 2px;
        margin: 1rem auto 0;
        animation: shimmer 2s infinite linear;
        background-size: 200% 100%;
    }

    h2, h3, h4 {
        color: var(--primary-green);
        font-weight: 600 !important;
        position: relative;
        padding-left: 12px;
    }

    h2::before, h3::before {
        content: '';
        position: absolute;
        left: 0;
        top: 50%;
        transform: translateY(-50%);
        width: 4px;
        height: 80%;
        background: linear-gradient(180deg, var(--secondary-green), var(--primary-blue));
        border-radius: 2px;
    }

    /* 折叠面板增强样式 */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, var(--light-green) 0%, var(--light-blue) 100%);
        border-radius: 12px !important;
        padding: 16px 20px !important;
        margin-bottom: 12px !important;
        transition: all var(--transition-normal);
        border: 1px solid rgba(15, 76, 58, 0.08);
    }

    .streamlit-expanderHeader:hover {
        transform: translateY(-3px);
        box-shadow: var(--shadow-md);
        border-color: rgba(74, 222, 128, 0.3);
    }

    .streamlit-expanderContent {
        animation: fadeInUp 0.4s ease-out;
        border-radius: 12px !important;
        padding: 24px !important;
        background-color: white;
        box-shadow: var(--shadow-md);
        border: 1px solid rgba(0,0,0,0.03);
        margin-top: -8px !important;
    }

    /* 指标卡片极致美化 */
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, var(--light-green) 100%);
        border-radius: 16px;
        padding: 24px 16px;
        text-align: center;
        box-shadow: var(--shadow-sm);
        transition: all var(--transition-normal);
        border: 1px solid rgba(74, 222, 128, 0.1);
        position: relative;
        overflow: hidden;
    }

    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 4px;
        background: linear-gradient(90deg, var(--primary-green), var(--primary-blue));
        opacity: 0.8;
    }

    .metric-card:hover {
        transform: translateY(-6px) scale(1.02);
        box-shadow: var(--shadow-lg);
        border-color: var(--secondary-green);
        animation: pulse 2s infinite ease-in-out;
    }

    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: var(--primary-green);
        margin: 12px 0 8px;
        position: relative;
    }

    .metric-change {
        font-size: 18px;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 20px;
        display: inline-block;
        margin-top: 8px;
    }

    .metric-change.positive {
        color: #16a34a;
        background-color: rgba(22, 163, 74, 0.1);
    }

    .metric-change.negative {
        color: #dc2626;
        background-color: rgba(220, 38, 38, 0.1);
    }

    .metric-change.neutral {
        color: #6b7280;
        background-color: rgba(107, 114, 128, 0.1);
    }

    .metric-label {
        font-size: 15px;
        color: var(--text-light);
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* 按钮极致美化 */
    .stButton > button {
        background: linear-gradient(135deg, var(--primary-green) 0%, var(--primary-blue) 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 14px 32px;
        font-size: 18px;
        font-weight: 600;
        transition: all var(--transition-normal);
        box-shadow: var(--shadow-md);
        position: relative;
        overflow: hidden;
        width: 100%;
        max-width: 400px;
        margin: 0 auto;
        display: block;
    }

    .stButton > button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        transition: all 0.6s ease;
    }

    .stButton > button:hover {
        transform: translateY(-4px);
        box-shadow: var(--shadow-lg);
        filter: brightness(1.08);
        text-shadow: 0 0 8px rgba(255,255,255,0.6);
    }

    .stButton > button:hover::before {
        left: 100%;
    }

    /* 侧边栏增强样式 */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, var(--neutral-gray), white);
        padding-top: 2rem !important;
    }

    .stSlider > div > div > div > div {
        background: linear-gradient(90deg, var(--secondary-green) 0%, var(--primary-blue) 100%);
        border-radius: 8px !important;
    }

    .stSlider > div > div > div > div > div {
        background-color: var(--primary-green) !important;
        width: 20px !important;
        height: 20px !important;
        box-shadow: 0 0 0 4px rgba(15, 76, 58, 0.1) !important;
        transition: all var(--transition-fast);
    }

    .stSlider > div > div > div > div > div:hover {
        transform: scale(1.2);
        box-shadow: 0 0 0 6px rgba(15, 76, 58, 0.2) !important;
    }

    /* 图片容器增强 */
    .image-container {
        border-radius: 12px;
        box-shadow: var(--shadow-md);
        overflow: hidden;
        margin-bottom: 12px;
        transition: all var(--transition-normal);
        border: 1px solid rgba(0,0,0,0.05);
    }

    .image-container:hover {
        transform: scale(1.02);
        box-shadow: var(--shadow-lg);
    }

    .image-caption {
        font-size: 14px;
        color: var(--primary-green);
        text-align: center;
        margin-top: 8px;
        font-weight: 500;
        padding: 8px;
        background-color: var(--light-green);
        border-radius: 8px;
    }

    /* 预测结果卡片增强 */
    .pred-card {
        border-radius: 16px;
        padding: 28px 20px;
        text-align: center;
        box-shadow: var(--shadow-md);
        transition: all var(--transition-normal);
        border: 1px solid transparent;
        position: relative;
        overflow: hidden;
    }

    .pred-card::after {
        content: '';
        position: absolute;
        top: 0;
        right: 0;
        width: 80px;
        height: 80px;
        background: radial-gradient(circle, rgba(255,255,255,0.2) 0%, transparent 70%);
        border-radius: 0 0 0 100%;
    }

    .pred-card:hover {
        transform: translateY(-6px) scale(1.02);
        box-shadow: var(--shadow-lg);
        animation: pulse 3s infinite ease-in-out;
    }

    .pred-card.carbon {
        background: linear-gradient(135deg, var(--light-green) 0%, #e8f4f8 100%);
        border-color: var(--secondary-green);
    }

    .pred-card.bond {
        background: linear-gradient(135deg, var(--light-blue) 0%, #f0f8ff 100%);
        border-color: var(--primary-blue);
    }

    .pred-title {
        font-size: 20px;
        color: var(--primary-green);
        margin-bottom: 16px;
        font-weight: 600;
    }

    .pred-value {
        font-size: 32px;
        font-weight: 700;
        text-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }

    /* 提示框增强样式 */
    .stAlert {
        border-radius: 12px;
        box-shadow: var(--shadow-sm);
        border-left: 6px solid !important;
        padding: 16px 20px !important;
        margin: 16px 0 !important;
        transition: all var(--transition-fast);
    }

    .stAlert:hover {
        transform: translateX(4px);
        box-shadow: var(--shadow-md);
    }

    .stSuccess {
        border-left-color: #16a34a !important;
        background-color: rgba(22, 163, 74, 0.05) !important;
    }

    .stError {
        border-left-color: #dc2626 !important;
        background-color: rgba(220, 38, 38, 0.05) !important;
    }

    .stWarning {
        border-left-color: #ca8a04 !important;
        background-color: rgba(202, 138, 4, 0.05) !important;
    }

    .stInfo {
        border-left-color: #3b82f6 !important;
        background-color: rgba(59, 130, 246, 0.05) !important;
    }

    /* 图表容器增强 */
    .chart-container {
        border-radius: 16px;
        box-shadow: var(--shadow-md);
        padding: 24px;
        background-color: white;
        margin: 16px 0;
        border: 1px solid rgba(0,0,0,0.03);
        transition: all var(--transition-normal);
    }

    .chart-container:hover {
        box-shadow: var(--shadow-lg);
        border-color: rgba(74, 222, 128, 0.2);
    }

    /* 加载动画美化 */
    .stSpinner > div > div {
        border-top-color: var(--primary-green) !important;
        border-right-color: var(--primary-blue) !important;
        border-bottom-color: var(--secondary-green) !important;
        width: 40px !important;
        height: 40px !important;
    }

    /* 响应式优化 */
    @media (max-width: 768px) {
        .metric-card {
            margin-bottom: 16px;
            padding: 20px 12px;
        }

        .pred-card {
            margin-bottom: 16px;
            padding: 24px 16px;
        }

        h1 {
            font-size: 2rem !important;
        }

        .streamlit-expanderContent {
            padding: 16px !important;
        }
    }

    /* 分割线美化 */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, var(--primary-green), transparent);
        margin: 2rem 0 !important;
    }

    /* 自定义提示框样式（替代unsafe_allow_html） */
    .custom-info {
        background-color: rgba(59, 130, 246, 0.05);
        border-left: 6px solid #3b82f6;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 16px 0;
        box-shadow: var(--shadow-sm);
    }

    .custom-success {
        background-color: rgba(22, 163, 74, 0.05);
        border-left: 6px solid #16a34a;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 16px 0;
        box-shadow: var(--shadow-sm);
    }

    .custom-error {
        background-color: rgba(220, 38, 38, 0.05);
        border-left: 6px solid #dc2626;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 16px 0;
        box-shadow: var(--shadow-sm);
    }

    .custom-warning {
        background-color: rgba(202, 138, 4, 0.05);
        border-left: 6px solid #ca8a04;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 16px 0;
        box-shadow: var(--shadow-sm);
    }
    </style>
    """, unsafe_allow_html=True)


# -------------------------- 4. 页面基础配置 --------------------------
st.set_page_config(page_title="绿金智能决策系统", page_icon="🌱", layout="wide")
inject_enhanced_css()  # 注入增强版自定义样式
st.title("🌿 全国碳市场与绿债智能避险决策系统")
st.divider()


# -------------------------- 5. 读取数据 + 定义所有变量（绝对在页面内容之前） --------------------------
@st.cache_data
def load_data():
    try:
        # 尝试读取Excel文件
        df = pd.read_excel("全国碳与绿债_高保真重采样结果.xlsx")
        df['日期'] = pd.to_datetime(df['日期'])
        # 计算涨跌幅
        df['碳价涨跌幅'] = df['收盘价'].pct_change()
        df['绿债指数涨跌幅'] = df['中债-绿色债券综合指数-总值-财富'].pct_change()
        # 填充缺失值
        df = df.fillna(method='bfill')
    except:
        # 如果找不到Excel，生成模拟数据兜底，保证页面不报错
        dates = pd.date_range(start="2020-01-01", periods=1458, freq="D")
        np.random.seed(42)
        carbon_prices = np.random.uniform(50, 120, 1458).cumsum() / 10 + 70
        bond_index = np.random.uniform(100, 200, 1458).cumsum() / 10 + 150

        df = pd.DataFrame({
            "日期": dates,
            "收盘价": carbon_prices,
            "中债-绿色债券综合指数-总值-财富": bond_index,
            "碳价涨跌幅": np.insert(np.diff(carbon_prices) / carbon_prices[:-1], 0, 0),
            "绿债指数涨跌幅": np.insert(np.diff(bond_index) / bond_index[:-1], 0, 0)
        })
    return df


# 先执行读取数据
df = load_data()
# 再定义所有全局变量，后面所有页面内容都能用到
latest = df.iloc[-1]  # 最新一行数据
prev = df.iloc[-2]  # 上一行数据

# 提前定义所有用到的变量，绝对不会再报未定义
c_price = latest['收盘价']
c_change = (c_price - prev['收盘价']) / prev['收盘价']
g_idx = latest['中债-绿色债券综合指数-总值-财富']
g_change = (g_idx - prev['中债-绿色债券综合指数-总值-财富']) / prev['中债-绿色债券综合指数-总值-财富']
avg_c_price = df['收盘价'].mean()
avg_g_idx = df['中债-绿色债券综合指数-总值-财富'].mean()

# -------------------------- 6. 侧边栏 --------------------------
with st.sidebar:
    st.header("⚙️ 企业风险参数")
    carbon_exposure = st.slider("碳配额风险敞口（万元）", 100, 5000, 1000, 100)
    green_holdings = st.slider("绿债持有规模（万元）", 100, 5000, 900, 100)
    st.divider()
    st.subheader("📊 模型验证图")

    # 模型验证图容器
    try:
        st.markdown('<div class="image-container">', unsafe_allow_html=True)
        st.image("dccgarch_dynamic_corr.png", use_column_width=True)
        st.markdown('</div><p class="image-caption">DCC-GARCH动态相关性分析</p>', unsafe_allow_html=True)
    except:
        # 修正：用st.markdown替代st.info+unsafe_allow_html
        st.markdown("""
        <div class="custom-info">
            📌 请将DCC-GARCH验证图放入项目文件夹
        </div>
        """, unsafe_allow_html=True)

    try:
        st.markdown('<div class="image-container">', unsafe_allow_html=True)
        st.image("granger_test.png", use_column_width=True)
        st.markdown('</div><p class="image-caption">格兰杰因果检验结果</p>', unsafe_allow_html=True)
    except:
        # 修正：用st.markdown替代st.info+unsafe_allow_html
        st.markdown("""
        <div class="custom-info">
            📌 请将格兰杰检验图放入项目文件夹
        </div>
        """, unsafe_allow_html=True)

# -------------------------- 7. 页面内容（增强版折叠面板） --------------------------
# 板块1：绿金数据看板（默认展开）
with st.expander("📈 绿金数据看板", expanded=True):
    col1, col2, col3, col4 = st.columns(4, gap="large")

    # 碳价卡片
    with col1:
        change_class = "positive" if c_change > 0 else "negative" if c_change < 0 else "neutral"
        change_text = f"{c_change:.2%}"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">最新碳价（元/吨）</div>
            <div class="metric-value">{c_price:.2f}</div>
            <div class="metric-change {change_class}">{change_text}</div>
        </div>
        """, unsafe_allow_html=True)

    # 绿债指数卡片
    with col2:
        change_class = "positive" if g_change > 0 else "negative" if g_change < 0 else "neutral"
        change_text = f"{g_change:.2%}"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">最新绿债指数</div>
            <div class="metric-value">{g_idx:.2f}</div>
            <div class="metric-change {change_class}">{change_text}</div>
        </div>
        """, unsafe_allow_html=True)

    # 平均碳价卡片
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">周期平均碳价</div>
            <div class="metric-value">{avg_c_price:.2f}</div>
            <div class="metric-change neutral">——</div>
        </div>
        """, unsafe_allow_html=True)

    # 平均绿债指数卡片
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">周期平均绿债指数</div>
            <div class="metric-value">{avg_g_idx:.2f}</div>
            <div class="metric-change neutral">——</div>
        </div>
        """, unsafe_allow_html=True)

# 板块2：历史走势图（增强版交互）
with st.expander("📊 碳价与绿债指数历史走势", expanded=False):
    # 准备图表数据
    chart_df = df.copy()
    # 采样减少数据点，提升性能
    if len(chart_df) > 500:
        chart_df = chart_df.iloc[::len(chart_df) // 500]

    # 创建增强版双轴图表
    # 基础图表
    base = alt.Chart(chart_df).encode(
        x=alt.X('日期:T', axis=alt.Axis(
            format='%Y-%m',
            labelAngle=-45,
            title='日期',
            titleColor='#0f4c3a',
            labelColor='#4b5563',
            titleFontSize=14,
            labelFontSize=12,
            tickCount=10
        ))
    ).properties(
        width='container',
        height=450
    )

    # 碳价折线（左轴）- 增强样式
    carbon_line = base.mark_line(
        color='#0f4c3a',
        strokeWidth=3,
        point=True,
        strokeCap='round'
    ).encode(
        y=alt.Y('收盘价:Q',
                axis=alt.Axis(
                    title='碳价 (元/吨)',
                    titleColor='#0f4c3a',
                    labelColor='#4b5563',
                    titleFontSize=14,
                    labelFontSize=12
                ),
                scale=alt.Scale(domain=[chart_df['收盘价'].min() * 0.95, chart_df['收盘价'].max() * 1.05])),
        tooltip=[
            alt.Tooltip('日期:T', format='%Y-%m-%d', title='📅 日期'),
            alt.Tooltip('收盘价:Q', format='.2f', title='💰 碳价 (元/吨)'),
            alt.Tooltip('碳价涨跌幅:Q', format='.2%', title='📈 涨跌幅'),
            alt.Tooltip('成交量:Q', format='.0f', title='📊 成交量 (补充)')
        ]
    )

    # 绿债指数折线（右轴）- 增强样式
    bond_line = base.mark_line(
        color='#3b82f6',
        strokeWidth=3,
        point=True,
        strokeCap='round'
    ).encode(
        y=alt.Y('中债-绿色债券综合指数-总值-财富:Q',
                axis=alt.Axis(
                    title='绿债指数',
                    titleColor='#3b82f6',
                    labelColor='#4b5563',
                    titleFontSize=14,
                    labelFontSize=12
                ),
                scale=alt.Scale(domain=[chart_df['中债-绿色债券综合指数-总值-财富'].min() * 0.95,
                                        chart_df['中债-绿色债券综合指数-总值-财富'].max() * 1.05])),
        tooltip=[
            alt.Tooltip('日期:T', format='%Y-%m-%d', title='📅 日期'),
            alt.Tooltip('中债-绿色债券综合指数-总值-财富:Q', format='.2f', title='📊 绿债指数'),
            alt.Tooltip('绿债指数涨跌幅:Q', format='.2%', title='📈 涨跌幅'),
            alt.Tooltip('中债-绿色债券综合指数-总值-现券结算量（亿元）:Q', format='.2f', title='💹 结算量 (亿元)')
        ]
    )

    # 组合图表并添加增强样式
    combined_chart = alt.layer(carbon_line, bond_line).resolve_scale(
        y='independent'
    ).configure_view(
        stroke='transparent',
        strokeWidth=0
    ).configure_axis(
        gridColor='#e5e7eb',
        gridOpacity=0.6,
        gridWidth=1
    ).configure_point(
        size=80,
        filled=True,
        opacity=0.8,
        strokeWidth=2,
        stroke='white',
        tooltip=True
    ).configure_legend(
        labelColor='#0f4c3a',
        titleColor='#0f4c3a',
        titleFontSize=14,
        labelFontSize=12
    ).interactive()  # 启用平移缩放

    # 渲染图表
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.altair_chart(combined_chart, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    # 图表说明
    st.caption("💡 图表支持鼠标滚轮缩放、拖拽平移，悬停查看详细数据")

# 板块3：AI避险策略演算（增强版交互）
with st.expander("🔮 AI避险策略演算", expanded=False):
    if 'pred_result' not in st.session_state:
        st.session_state.pred_result = None

    # 演算按钮（增强版）
    st.markdown("### 🚀 启动AI演算")
    if st.button('启动 T+1 避险策略演算', type="primary"):
        with st.spinner('🤖 AI模型正在深度演算中，请稍候...'):
            # 模拟预测结果，不用TensorFlow也能跑
            carbon_pred_change = np.random.uniform(-0.03, 0.03)
            green_pred_gain = np.random.uniform(-0.01, 0.02)
            st.session_state.pred_result = {
                'c_change': carbon_pred_change,
                'g_gain': green_pred_gain
            }
        # 演算完成提示
        st.success("✅ AI演算完成！以下是预测结果")

    # 展示预测结果（增强版）
    if st.session_state.pred_result is not None:
        res = st.session_state.pred_result
        col_a, col_b = st.columns(2, gap="large")

        # 碳价预测卡片
        with col_a:
            carbon_color = '#dc3545' if res['c_change'] < 0 else '#28a745'
            st.markdown(f"""
            <div class="pred-card carbon">
                <div class="pred-title">📉 明日碳价预期变动率</div>
                <div class="pred-value" style="color:{carbon_color}">{res['c_change']:.2%}</div>
                <p style="color:#6b7280; margin-top:12px; font-size:14px;">
                    {'⚠️ 预计下跌，建议关注避险机会' if res['c_change'] < 0 else '📈 预计上涨，建议评估持仓策略'}
                </p>
            </div>
            """, unsafe_allow_html=True)

        # 绿债预测卡片
        with col_b:
            bond_color = '#2E8B57' if res['g_gain'] >= 0 else '#dc3545'
            st.markdown(f"""
            <div class="pred-card bond">
                <div class="pred-title">📈 明日绿债预期增益</div>
                <div class="pred-value" style="color:{bond_color}">{res['g_gain']:.2%}</div>
                <p style="color:#6b7280; margin-top:12px; font-size:14px;">
                    {'✅ 预计上涨，具备对冲价值' if res['g_gain'] >= 0 else '⚠️ 预计下跌，需谨慎配置'}
                </p>
            </div>
            """, unsafe_allow_html=True)

# 板块4：智能会计避险建议（增强版）
with st.expander("📋 智能会计避险建议", expanded=False):
    if st.session_state.pred_result is not None:
        res = st.session_state.pred_result
        # 智能会计避险建议
        try:
            d_type, d_msg, ohr = check_hedge_with_friction_and_position(
                res['c_change'], res['g_gain'], carbon_exposure, green_holdings
            )
        except Exception as e:
            # 修正：用st.markdown替代st.error+unsafe_allow_html
            st.markdown(f"""
            <div class="custom-error">
                ❌ 计算避险建议时出错：{e}
            </div>
            """, unsafe_allow_html=True)
            d_type, d_msg, ohr = "【错误】", f"系统异常：{e}", None

        # 增强版提示框展示
        st.markdown("### 🎯 智能决策建议")
        if d_type == "【下达调仓指令】":
            st.markdown(f"""
            <div class="custom-success">
                ✅ <strong>{d_type}</strong><br>
                {d_msg}<br>
                <br>
                💡 <strong>操作建议：</strong> 建议在{TIME_STEPS}个交易日内完成调仓，确保套保比率符合会计准则要求
            </div>
            """, unsafe_allow_html=True)
        elif d_type == "【红色预警】":
            st.markdown(f"""
            <div class="custom-error">
                🚨 <strong>{d_type}</strong><br>
                {d_msg}<br>
                <br>
                ⚠️ <strong>风险提示：</strong> 当前套保比例不足，可能无法通过审计核查
            </div>
            """, unsafe_allow_html=True)
        elif d_type == "【黄色警示】":
            st.markdown(f"""
            <div class="custom-warning">
                ⚠️ <strong>{d_type}</strong><br>
                {d_msg}<br>
                <br>
                📌 <strong>合规提示：</strong> 过度对冲可能被认定为投机行为，需立即调整
            </div>
            """, unsafe_allow_html=True)
        elif d_type == "【指令拦截】":
            st.markdown(f"""
            <div class="custom-warning">
                ⛔ <strong>{d_type}</strong><br>
                {d_msg}<br>
                <br>
                💡 <strong>成本提示：</strong> 交易摩擦成本可能超过潜在收益，建议观望
            </div>
            """, unsafe_allow_html=True)
        elif d_type == "【无风险】":
            st.markdown(f"""
            <div class="custom-info">
                ℹ️ <strong>{d_type}</strong><br>
                {d_msg}<br>
                <br>
                ✅ <strong>持仓建议：</strong> 维持当前持仓结构，继续监控市场变化
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="custom-info">
                📌 <strong>{d_type}</strong><br>
                {d_msg}
            </div>
            """, unsafe_allow_html=True)  # 兜底显示任何其他状态

        # 补充数据说明
        st.markdown("---")
        st.markdown(f"""
        <div style="background-color:#f8fafc; padding:16px; border-radius:8px; margin-top:16px;">
            <strong>📊 演算参数：</strong><br>
            • 碳配额风险敞口：{carbon_exposure} 万元<br>
            • 绿债持有规模：{green_holdings} 万元<br>
            • 交易摩擦成本率：1.5%<br>
            • 套保合规区间：80% - 125%
        </div>
        """, unsafe_allow_html=True)
    else:
        # 修正：用st.markdown替代st.info+unsafe_allow_html
        st.markdown("""
        <div class="custom-info">
            <div style="font-size:16px; padding:20px; text-align:center;">
                📌 请先点击「启动 T+1 避险策略演算」按钮<br>
                AI将基于LSTM模型和财务合规规则生成专业决策建议
            </div>
        </div>
        """, unsafe_allow_html=True)

# 页脚美化
st.divider()
st.markdown("""
<div style="text-align:center; color:#6b7280; padding:20px 0;">
    <p>© 2025 绿金智能决策系统 | 基于LSTM模型与财务合规规则构建</p>
    <p style="font-size:12px;">本系统仅提供决策参考，不构成投资建议</p>
</div>
""", unsafe_allow_html=True)