import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime
from PIL import Image

st.set_page_config(page_title="宜宾智慧景区客流预测系统", page_icon="🏞️", layout="wide")

# ========== 路径完全正确，本地/线上都能用 ==========
MODEL_PATH = "models/"
IMAGE_PATH = "images/"
DATA_PATH = "clean_flow_data.csv"

SPOTS = ["五粮液景区", "兴文石海", "合江门", "李庄古镇", "蜀南竹海"]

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

# 图片hover效果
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

# 加载模型
@st.cache_resource
def load_model(spot):
    try:
        return joblib.load(f"{MODEL_PATH}{spot}_model.pkl")
    except:
        return None

# 加载数据
@st.cache_data
def load_data():
    try:
        df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
        df.rename(columns={"scene_name":"spot","flow_num":"flow"},inplace=True)
        return df
    except:
        return pd.DataFrame()

# ========== 核心：自动找图片，首页+预测页都能用 ==========
def get_spot_image(spot):
    mapping = {
        "五粮液景区": "酒1.png",
        "兴文石海": "石海1.png",
        "合江门": "合江门1.jpg",
        "李庄古镇": "李庄1.png",
        "蜀南竹海": "竹海1.png"
    }
    filename = mapping.get(spot)
    path = os.path.join(IMAGE_PATH, filename)
    if os.path.exists(path):
        return path
    return None

# 加载多张图（轮播用）
def get_spot_images(spot):
    imgs = []
    mapping = {
        "五粮液景区": ["酒1.png","酒2.png","酒3.png"],
        "兴文石海": ["石海1.png","石海2.png","石海3.png"],
        "合江门": ["合江门1.jpg","合江门3.png"],
        "李庄古镇": ["李庄1.png","李庄2.png","李庄3.png"],
        "蜀南竹海": ["竹海1.png"]
    }
    for f in mapping.get(spot,[]):
        p = os.path.join(IMAGE_PATH,f)
        if os.path.exists(p):
            imgs.append(p)
    return imgs

# 预测
def predict_flow(spot,temp,rain_prob,is_holiday,is_activity,is_weekend,month):
    model = load_model(spot)
    if not model: return 0
    f = pd.DataFrame([[temp,rain_prob,is_holiday,is_activity,is_weekend,month]],
                     columns=["temp","rain_prob","is_holiday","is_activity","is_weekend","month"])
    return max(0,int(model.predict(f)[0]))

# ================== 主界面 ==================
def main():
    st.title("🏞️ 宜宾智慧景区客流预测系统")
    tab1, tab2, tab3, tab4 = st.tabs(["🏠 首页","🔮 客流预测","📊 数据可视化","ℹ️ 关于"])

    # ========== 首页：每个景区都显示图片 ==========
    with tab1:
        st.header("宜宾五大核心景区")
        cols = st.columns(5)
        for i, spot in enumerate(SPOTS):
            with cols[i]:
                img_path = get_spot_image(spot)
                if img_path:
                    st.image(img_path, caption=spot, use_column_width=True)
                st.subheader(spot)
                st.write(SPOT_INTRO[spot])

    # ========== 客流预测：也有图片 ==========
    with tab2:
        st.header("景区客流预测")
        c1,c2 = st.columns([1,2])
        with c1:
            spot = st.selectbox("选择景区",SPOTS)
            date = st.date_input("预测日期",datetime.now())
            temp = st.slider("气温(℃)",-10,40,25)
            rain_prob = st.slider("降水概率(%)",0,100,20)
            is_holiday = st.checkbox("节假日",False)
            is_activity = st.checkbox("活动",False)
            is_weekend = date.weekday()>=5
            month = date.month
            if st.button("🚀 预测"):
                res = predict_flow(spot,temp,rain_prob,int(is_holiday),int(is_activity),int(is_weekend),month)
                st.success(f"✅ 预测客流：{res} 人次")

        with c2:
            imgs = get_spot_images(spot)
            if imgs:
                idx = st.slider("浏览图片",0,len(imgs)-1,0) if len(imgs)>1 else 0
                st.image(imgs[idx],caption=f"{spot}风景",use_column_width=True)
            st.subheader(f"{spot}简介")
            st.write(SPOT_INTRO[spot])

    # 数据可视化
    with tab3:
        st.header("历史客流")
        df = load_data()
        if not df.empty:
            s = st.selectbox("景区",SPOTS)
            d = df[df["spot"]==s]
            if not d.empty:
                d["date"] = pd.to_datetime(d["date"],errors="coerce")
                st.line_chart(d.set_index("date")["flow"])

    with tab4:
        st.header("关于系统")
        st.write("📌 宜宾智慧景区客流预测系统")
        st.write("🔧 Python + Streamlit + 机器学习")

if __name__ == "__main__":
    main()