"""🌊 KKU Smart Flood AI V3.3 — Streamlit web application."""
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import data_analysis as da  # noqa: E402
from src import prediction as pred  # noqa: E402
from src import weather_api as wx  # noqa: E402

st.set_page_config(page_title="KKU Smart Flood AI", page_icon="🌊", layout="wide")

NO_DATA = "ไม่มีข้อมูล"
THAI_DAYS = ["จันทร์", "อังคาร", "พุธ", "พฤหัสบดี", "ศุกร์", "เสาร์", "อาทิตย์"]
STATUS_TH = {"normal": "ปกติ", "warning": "เฝ้าระวัง", "critical": "วิกฤต",
             "overbank": "ล้นตลิ่ง", "unknown": NO_DATA}
RISK_TEXT = {
    "LOW": ("🟢", "ความเสี่ยงอยู่ในระดับต่ำ ควรติดตามสภาพอากาศตามปกติ"),
    "MEDIUM": ("🟡", "ควรติดตามปริมาณฝนและระดับน้ำอย่างใกล้ชิด"),
    "HIGH": ("🔴", "ควรเฝ้าระวังสถานการณ์และติดตามประกาศจากหน่วยงานที่เกี่ยวข้อง"),
}
DISCLAIMER = ("ระบบนี้เป็นโครงงานเพื่อการศึกษาและสาธิตการใช้ Machine Learning และข้อมูล API "
              "ไม่ควรใช้แทนระบบเตือนภัยอย่างเป็นทางการ")


# ---------------------------------------------------------------- cached API calls
@st.cache_data(ttl=300, show_spinner="กำลังดึงข้อมูล ThaiWater...")
def get_thaiwater(province):
    return wx.fetch_thaiwater_province(province)


@st.cache_data(ttl=300, show_spinner=False)
def get_weather(province):
    return wx.fetch_current_weather(province)


@st.cache_data(ttl=600, show_spinner=False)
def get_forecast(province):
    return wx.fetch_forecast(province)


@st.cache_data(ttl=600, show_spinner="กำลังโหลดแผนที่ฝน...")
def get_rain_map():
    return wx.fetch_rain_map_points()


def fmt(value, unit="", digits=1):
    return NO_DATA if value is None else f"{value:.{digits}f}{unit}"


def fmt_int(value):
    return NO_DATA if value is None else str(int(value))


# ---------------------------------------------------------------- header
st.title("🌊 KKU Smart Flood AI")
st.write("ระบบ AI สำหรับประเมินความเสี่ยงน้ำท่วมจากข้อมูลฝน ระดับน้ำ และสถานีตรวจวัดจริง")
st.caption("V3.3 · ข้อมูลจาก ThaiWater และ Open-Meteo เป็นข้อมูลจริง แต่โมเดล AI เป็น Prototype "
           "ที่ฝึกจาก Synthetic Dataset (ข้อมูลจำลอง)")

# ---------------------------------------------------------------- Section 1
st.header("1. เลือกจังหวัดและอัปเดตข้อมูล API")
provinces = sorted(wx.PROVINCES)
province = st.selectbox("จังหวัด (77 จังหวัด)", provinces, index=provinces.index("ขอนแก่น"))
if st.button("🔄 อัปเดตข้อมูล ThaiWater + สภาพอากาศ"):
    st.cache_data.clear()
    st.rerun()

tw = get_thaiwater(province)
weather = get_weather(province)
summary, rain = tw["summary"], tw["rain"]

if tw["errors"]:
    with st.expander(f"⚠️ ThaiWater: ดึงข้อมูลบางส่วนไม่ได้ ({len(tw['errors'])} รายการ)"):
        for e in tw["errors"]:
            st.write("-", e)
st.caption("ปริมาณฝน = ค่าสูงสุดจากสถานีวัดฝนของ ThaiWater ในจังหวัดที่เลือก "
           "หาก API ไม่มีข้อมูลจะแสดงว่า \"ไม่มีข้อมูล\" และไม่สร้างค่าขึ้นเอง")

c = st.columns(4)
c[0].metric("Rain 1h", fmt(rain.get("1h"), " mm"))
c[1].metric("Rain 24h", fmt(rain.get("24h"), " mm"))
c[2].metric("Rain 3d", fmt(rain.get("3d"), " mm"))
c[3].metric("Rain 7d", fmt(rain.get("7d"), " mm"))

c = st.columns(4)
c[0].metric("Max Water Level", fmt(summary["max_level"], " m", 2))
c[1].metric("Water Trend", summary["trend"] or NO_DATA)
c[2].metric("Overbank Stations", fmt_int(summary["overbank"]))
c[3].metric("Warning/Critical Stations", fmt_int(summary["warning_critical"]))

st.subheader("สถานีระดับน้ำล่าสุด")
if tw["stations"]:
    st.dataframe(pd.DataFrame([{
        "สถานี": s["name"],
        "ระดับน้ำ (ม.)": s["level"],
        "เวลาข้อมูล": s["time"] or NO_DATA,
        "สถานะ": STATUS_TH.get(s["status"], NO_DATA),
    } for s in tw["stations"]]), use_container_width=True, hide_index=True)
else:
    st.info("ไม่พบข้อมูลสถานีระดับน้ำของจังหวัดนี้จาก ThaiWater ในขณะนี้")

# Weather Forecast 7 days — placed right after the water-level station table
st.subheader(f"Weather Forecast 7 วัน — {province}")
rows, ferr = get_forecast(province)
if ferr or not rows:
    st.info(f"ไม่สามารถโหลดพยากรณ์อากาศได้ ({ferr or NO_DATA})")
else:
    cols = st.columns(len(rows))
    for i, (col, r) in enumerate(zip(cols, rows)):
        d = datetime.strptime(r["date"], "%Y-%m-%d")
        icon, desc = wx.wmo_to_thai(r["code"])
        label = "วันนี้" if i == 0 else THAI_DAYS[d.weekday()]
        with col:
            st.markdown(
                f"**{label}**  \n{d.strftime('%d/%m')}  \n\n{icon}  \n{desc}  \n\n"
                f"🌡️ {fmt(r['tmax'], '°', 0)} / {fmt(r['tmin'], '°', 0)}  \n"
                f"🌧️ {fmt(r['precip'], ' mm')}  \n"
                f"☔ {fmt(r['prob'], '%', 0)}  \n"
                f"💨 {fmt(r['wind'], ' km/h', 0)}")
    st.caption("พยากรณ์จาก Open-Meteo ณ จุดพิกัดตัวแทนของจังหวัด (Weather Grid Point) "
               "ไม่ใช่ข้อมูลจากสถานีตรวจอากาศ")

# Rain map
st.subheader("แผนที่ฝน 24 ชั่วโมงย้อนหลัง")
points, source, merr = get_rain_map()
if not points:
    st.info(f"ไม่พบข้อมูลแผนที่ฝน ({merr})")
else:
    try:
        import folium
        from streamlit_folium import st_folium

        m = folium.Map(location=wx.PROVINCES[province], zoom_start=6, tiles="OpenStreetMap")
        for lat, lon, name, mm in points:
            folium.CircleMarker(
                [lat, lon], radius=6, color=wx.rain_color(mm), fill=True,
                fill_color=wx.rain_color(mm), fill_opacity=0.8,
                tooltip=f"{name}: {mm:.1f} mm").add_to(m)
        st_folium(m, height=480, use_container_width=True, returned_objects=[])
    except ImportError:
        st.warning("ไม่พบ folium / streamlit-folium — ติดตั้งด้วย pip install -r requirements.txt")
        st.dataframe(pd.DataFrame(points, columns=["lat", "lon", "สถานี/จังหวัด", "ฝน 24 ชม. (mm)"]),
                     use_container_width=True, hide_index=True)
    st.caption(f"แหล่งข้อมูล: {source} · จำนวนจุด: {len(points)}")
    st.markdown(" ".join(
        f"<span style='background:{color};padding:2px 8px;border-radius:4px;"
        f"color:#000;font-size:0.8rem'>{label}</span>" for _, label, color in wx.RAIN_LEGEND),
        unsafe_allow_html=True)

# ---------------------------------------------------------------- Section 2
st.header("2. AI Flood Risk Analysis")

try:
    bundle = pred.load_bundle()
except Exception as exc:  # noqa: BLE001
    st.error(f"โหลด/ฝึกโมเดลไม่สำเร็จ: {exc}")
    st.stop()

DEFAULTS = {"in_rain": 50.0, "in_water": 2.0, "in_hum": 75.0, "in_temp": 30.0}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("history", [])


def fill_from_api():
    """Fill inputs from real API values (only those that exist). Water level stays manual."""
    r24 = rain.get("24h")
    if r24 is not None:
        st.session_state.in_rain = float(min(max(r24, 0), 500))
    if weather.get("humidity") is not None:
        st.session_state.in_hum = float(min(max(weather["humidity"], 0), 100))
    if weather.get("temperature") is not None:
        st.session_state.in_temp = float(min(max(weather["temperature"], -10), 50))


st.caption("โมเดลรับค่า Rainfall, Water Level, Humidity, Temperature — ปุ่มด้านล่างจะดึงฝน 24 ชม. "
           "ความชื้น และอุณหภูมิจาก API (ถ้ามี) ส่วนระดับน้ำ (Water_Level_m ช่วง 0–10 m "
           "ตามข้อมูลฝึก) ต้องกรอกเอง เพราะค่าระดับน้ำของสถานีอ้างอิงคนละฐานกับข้อมูลฝึก")
if weather.get("error"):
    st.caption(f"⚠️ สภาพอากาศปัจจุบัน: {weather['error']}")
else:
    st.caption(f"สภาพอากาศปัจจุบัน (Open-Meteo, จุดตัวแทนจังหวัด): "
               f"{fmt(weather['temperature'], ' °C')} · ความชื้น {fmt(weather['humidity'], '%', 0)} · "
               f"ฝน {fmt(weather['precipitation'], ' mm')} · ลม {fmt(weather['wind'], ' km/h')}")
st.button("⬇️ ใช้ค่าจาก API", on_click=fill_from_api)

ic = st.columns(4)
rng = pred.INPUT_RANGES
in_rain = ic[0].number_input("Rainfall (mm)", *rng["Rainfall_mm"], key="in_rain", step=1.0)
in_water = ic[1].number_input("Water Level (m)", *rng["Water_Level_m"], key="in_water", step=0.1)
in_hum = ic[2].number_input("Humidity (%)", *rng["Humidity_percent"], key="in_hum", step=1.0)
in_temp = ic[3].number_input("Temperature (°C)", *rng["Temperature_C"], key="in_temp", step=0.5)

if st.button("🔮 ประเมินความเสี่ยง", type="primary"):
    data = {"Rainfall_mm": in_rain, "Water_Level_m": in_water,
            "Humidity_percent": in_hum, "Temperature_C": in_temp}
    try:
        label, probs = pred.predict_risk(data)
        safety = pred.apply_realtime_safety_layer(
            label, probs, {"overbank": summary["overbank"],
                           "warning_critical": summary["warning_critical"]})
        st.session_state.last_result = (province, safety)
        st.session_state.history.append({
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "จังหวัด": province,
            "Rainfall": in_rain, "Water Level": in_water, "Humidity": in_hum,
            "Temperature": in_temp, "Prediction (AI)": label, "Final (Safety Layer)": safety["final"]})
    except ValueError as exc:
        st.error(f"ข้อมูลนำเข้าไม่ถูกต้อง: {exc}")

if "last_result" in st.session_state:
    res_province, res = st.session_state.last_result
    left, right = st.columns(2)
    with left:
        st.subheader("🤖 AI Model (RandomForest Prototype)")
        st.metric("ผลทำนาย", res["model_pred"])
        st.bar_chart(pd.Series(res["model_probs"]).reindex(pred.LABELS).fillna(0))
        st.caption("ผลจากโมเดลที่ฝึกด้วย Synthetic Dataset")
    with right:
        st.subheader("🛡️ Real-time Safety Layer (กฎ ไม่ใช่ ML)")
        icon, text = RISK_TEXT[res["final"]]
        st.metric("ระดับความเสี่ยงสุดท้าย", f"{icon} {res['final']}")
        st.write(res["reason"])
        if res["changed"]:
            st.warning("ยกระดับความเสี่ยงด้วยข้อมูลสถานีจริง ไม่ใช่การเปลี่ยนผลการเรียนรู้ของโมเดล")
        st.write(text)
    st.caption(f"จังหวัดที่ใช้ตรวจสถานี: {res_province}")
st.warning(DISCLAIMER)

# ---------------------------------------------------------------- Section 3
st.header("3. AI Model Performance")
met = bundle["metrics"]
mc = st.columns(3)
mc[0].metric("Model Accuracy", f"{met['accuracy'] * 100:.2f}%")
mc[1].metric("Decision Trees", met["n_estimators"])
mc[2].metric("Training Dataset", f"{met['n_rows']:,} rows (synthetic)")
st.caption(f"Accuracy คำนวณจากชุดทดสอบ {met['n_test']} แถว (20%) ของ Synthetic Prototype Dataset "
           "ไม่ใช่ความแม่นยำของระบบพยากรณ์น้ำท่วมจริง")
if bundle.get("retrained_at_runtime"):
    st.caption("ℹ️ ไฟล์โมเดลเดิมใช้กับ scikit-learn เวอร์ชันนี้ไม่ได้ ระบบจึงฝึกโมเดลใหม่จาก "
               "data/flood_data.csv โดยอัตโนมัติ (ค่า Accuracy ด้านบนคำนวณจากการฝึกครั้งนี้)")

rep = pd.DataFrame({k: met["report"][k] for k in met["labels"]}).T[["precision", "recall", "f1-score", "support"]]
p1, p2 = st.columns(2)
p1.write("**Precision / Recall / F1-score**")
p1.dataframe(rep.round(3), use_container_width=True)
p2.write("**Confusion Matrix** (แถว = จริง, คอลัมน์ = ทำนาย)")
p2.dataframe(pd.DataFrame(met["confusion_matrix"], index=met["labels"], columns=met["labels"]),
             use_container_width=True)

st.subheader("Feature Importance")
fig = da.feature_importance_fig(bundle["importances"])
st.pyplot(fig)
plt.close(fig)

# ---------------------------------------------------------------- Section 4
st.header("4. Data Analysis")
df = da.load_dataset()
if df is None:
    st.info("ไม่พบ data/flood_data.csv — รัน python generate_data.py")
else:
    st.caption("วิเคราะห์จาก Synthetic Dataset (ข้อมูลจำลอง ไม่ใช่ข้อมูลน้ำท่วมจริง)")
    g1, g2 = st.columns(2)
    for col, builder in ((g1, da.risk_distribution_fig), (g2, da.rain_vs_water_fig)):
        f = builder(df)
        col.pyplot(f)
        plt.close(f)
    st.write("**Dataset Preview**")
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- Section 5
st.header("5. Prediction History")
if st.session_state.history:
    st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
else:
    st.write("ยังไม่มีประวัติการทำนาย")
if st.button("🗑️ Clear History"):
    st.session_state.history = []
    st.session_state.pop("last_result", None)
    st.rerun()

st.divider()
st.caption(DISCLAIMER)
