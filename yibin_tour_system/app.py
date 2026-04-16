import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime
from PIL import Image

st.set_page_config(page_title="宜宾智慧景区客流预测系统", page_icon="🏞️", layout="wide")

MODEL_PATH = "models/"
IMAGE_PATH = "images/"
DATA_PATH = "clean_flow_data.csv"

SPOTS = ["五粮液景区", "兴文石海", "合江门", "李庄古镇", "蜀南竹海"]

# ====================== 丰富景区简介 ======================
SPOT_INTRO = {
    "五粮液景区": """
五粮液景区坐落于酒都宜宾，是国家4A级旅游景区，也是中国唯一的白酒文化工业旅游示范区。
景区以五粮液生态酿酒区为核心，集酒文化博览、工业参观、园林景观于一体。
在这里可以感受百年窖池的历史底蕴、现代化酿酒生产线的震撼，以及“十里酒城”的独特香气与风貌，
是宜宾最具代表性的文化名片与必游地标之一。
""",
    "兴文石海": """
兴文石海是世界地质公园、国家级风景名胜区，被誉为“喀斯特地貌的天然博物馆”。
景区以奇特的石林、天坑、溶洞、地下河为主体景观，石海涌浪、大漏斗、天泉洞等景观举世闻名。
亿万年地质运动造就了雄、奇、险、幽、秀的绝美风光，兼具科考价值与观光体验，
是川南最具特色的自然奇观景区。
""",
    "合江门": """
合江门位于宜宾市中心，是金沙江、岷江、长江三江交汇之处，被称为“万里长江第一起点”。
这里是宜宾城市地标与历史文化象征，两江汇流一清一浊的自然奇观极为壮观。
沿江景观带、古城墙、地标广场共同构成了宜宾最美城市阳台，
既可俯瞰三江美景，也能感受宜宾千年码头文化。
""",
    "李庄古镇": """
李庄古镇是中国历史文化名镇，距今已有1400多年历史，素有“万里长江第一古镇”之称。
古镇以青石板路、明清古建筑、九宫十八庙闻名，更是抗战时期中国文化的大后方。
同济大学、中央研究院等曾迁址于此，留下厚重的历史文脉。
白肉、白糕、白酒被誉为“李庄三白”，人文与美食兼具。
""",
    "蜀南竹海": """
蜀南竹海是国家级风景名胜区、世界自然遗产预备名录，总面积达7万余亩。
景区内竹子种类58种，翠竹连绵、溪流纵横、飞瀑成群、湖泊点缀，
素有“中国最美竹海”之称，是天然氧吧与避暑胜地。
翡翠长廊、七彩飞瀑、仙寓硐等景点如诗如画，
是集山水、竹景、溶洞、人文于一体的生态旅游天堂。
"""
}

# ====================== 鼠标悬停微动效果 ======================
st.markdown("""
<style>
img {
    transition: all 0.3s ease;
    border-radius: 8px;
}
img:hover {
    transform: scale(1.05);
}
</style>
""", unsafe_allow_html=True)


# ====================== 工具函数 ======================
@st.cache_resource
def load_model(spot):
    try:
        return joblib.load(f"{MODEL_PATH}{spot}_model.pkl")
    except Exception as e:
        st.error(f"模型加载失败：{str(e)}")
        return None


@st.cache_data
def load_data():
    try:
        df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
        df.rename(columns={"scene_name": "spot", "flow_num": "flow"}, inplace=True)
        return df
    except Exception as e:
        st.error(f"数据加载失败：{str(e)}")
        return pd.DataFrame()


# ====================== 【修复】图片匹配逻辑（适配你的文件名） ======================
@st.cache_data
def load_images(spot):
    imgs = []
    if not os.path.exists(IMAGE_PATH):
        return imgs

    # 匹配规则：适配你的文件名
    match_rules = {
        "五粮液景区": ["酒1", "酒2", "酒3", "五粮液"],
        "兴文石海": ["石海1", "石海2", "石海3", "兴文石海"],
        "合江门": ["合江门1", "合江门3", "宜宾1", "宜宾2", "宜宾4", "合江门"],
        "李庄古镇": ["李庄1", "李庄2", "李庄3", "李庄"],
        "蜀南竹海": ["竹海1", "竹海1", "蜀南竹海"]
    }

    # 获取当前景区的匹配关键词
    keywords = match_rules.get(spot, [spot])

    for f in os.listdir(IMAGE_PATH):
        # 跳过非图片文件
        if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        # 匹配关键词
        if any(k in f for k in keywords):
            try:
                img = Image.open(os.path.join(IMAGE_PATH, f))
                imgs.append(img)
            except:
                continue

    # 只取前3张，不足3张则全部返回
    return imgs[:3]


def predict_flow(spot, temp, rain_prob, is_holiday, is_activity, is_weekend, month):
    model = load_model(spot)
    if model is None:
        return 0

    features = pd.DataFrame([[temp, rain_prob, is_holiday, is_activity, is_weekend, month]],
                            columns=["temp", "rain_prob", "is_holiday", "is_activity", "is_weekend", "month"])

    try:
        pred = model.predict(features)[0]
        return max(0, int(pred))
    except Exception as e:
        st.error(f"预测失败：{str(e)}")
        return 0


# ====================== 主程序 ======================
def main():
    st.title("🏞️ 宜宾智慧景区客流预测系统")
    tab1, tab2, tab3, tab4 = st.tabs(["🏠 首页", "🔮 客流预测", "📊 数据可视化", "ℹ️ 关于"])

    with tab1:
        st.header("宜宾五大核心景区介绍")
        cols = st.columns(5)
        for i, spot in enumerate(SPOTS):
            with cols[i]:
                imgs = load_images(spot)
                if imgs:
                    st.image(imgs[0], caption=spot, use_column_width=True)
                st.subheader(spot)
                st.write(SPOT_INTRO[spot])

        st.divider()
        st.subheader("系统功能概览")
        st.write(
            "基于历史客流数据，结合天气、节假日等特征，通过机器学习模型精准预测宜宾五大景区客流，助力景区运营管理与游客出行决策，打造宜宾智慧旅游新标杆。")

    with tab2:
        st.header("景区客流预测")
        col1, col2 = st.columns([1, 2])

        with col1:
            spot = st.selectbox("选择景区", SPOTS, key="predict_select")
            date = st.date_input("预测日期", datetime.now())
            temp = st.slider("平均气温(℃)", -10, 40, 25)
            rain_prob = st.slider("降水概率(%)", 0, 100, 20)
            is_holiday = st.checkbox("是否为节假日", False)
            is_activity = st.checkbox("是否有活动", False)
            is_weekend = st.checkbox("是否为周末", date.weekday() >= 5)
            month = date.month

            if st.button("🚀 开始预测"):
                result = predict_flow(
                    spot, temp, rain_prob,
                    1 if is_holiday else 0,
                    1 if is_activity else 0,
                    1 if is_weekend else 0,
                    month
                )
                if result > 0:
                    st.success(f"✅ 预测{spot}当日客流：**{result} 人次**")
                else:
                    st.error("❌ 预测失败，请检查模型文件或输入参数")

        with col2:
            imgs = load_images(spot)
            if imgs:
                # ====================== 【修复】滑动条异常问题 ======================
                max_idx = len(imgs) - 1
                if max_idx > 0:
                    idx = st.slider("浏览图片", 0, max_idx, 0, label_visibility="collapsed", key=f"carousel_{spot}")
                else:
                    idx = 0
                st.image(imgs[idx], caption=f"{spot}风景{idx + 1}", use_column_width=True)
            else:
                st.warning(f"⚠️ 未找到{spot}的相关图片，请检查images文件夹")

            st.subheader(f"{spot}简介")
            st.write(SPOT_INTRO[spot])

    with tab3:
        st.header("历史客流数据可视化")
        df = load_data()

        if df.empty:
            st.warning("❌ 未加载到数据，请检查 clean_flow_data.csv 文件")
            return
        if "spot" not in df.columns or "flow" not in df.columns:
            st.error(f"❌ 数据列缺失！当前列名：{df.columns.tolist()}")
            return

        spot_select = st.selectbox("选择景区查看历史数据", SPOTS, key="visual_select")
        df_filter = df[df["spot"] == spot_select]

        if df_filter.empty:
            st.info(f"ℹ️ 暂无 {spot_select} 的历史数据")
            return

        df_filter["date"] = pd.to_datetime(df_filter["date"], errors="coerce")
        df_filter = df_filter.dropna(subset=["date"])

        st.line_chart(df_filter.set_index("date")["flow"], use_container_width=True)
        st.subheader("数据明细")
        st.dataframe(df_filter[["date", "spot", "flow", "temp", "rain_prob"]], use_container_width=True)

    with tab4:
        st.header("关于本系统")
        st.write("📌 项目名称：宜宾智慧景区客流预测系统")
        st.write("🔧 技术栈：Python、Streamlit、RandomForest、Pandas、Joblib")
        st.write("📊 数据来源：宜宾市文旅局、历史客流数据、天气爬虫数据")
        st.write("🎯 核心功能：景区客流预测、历史数据可视化、景区信息展示")
        st.write("🌟 项目价值：为景区运营、游客出行、文旅规划提供数据支撑，助力宜宾智慧旅游建设")


if __name__ == "__main__":
    main()