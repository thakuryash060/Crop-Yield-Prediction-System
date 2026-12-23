import base64
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yield_pipeline.joblib"
DATA_PATH = BASE_DIR / "yield_df.csv"
HERO_PATH = BASE_DIR / "static" / "images" / "hero.jpg"

RAINFALL = "average_rain_fall_mm_per_year"
PESTICIDES = "pesticides_tonnes"
YIELD = "hg/ha_yield"
HG_PER_TONNE = 10_000

st.set_page_config(page_title="YieldSense AI", page_icon="🌾", layout="centered")


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_history():
    columns = ["Area", "Item", "Year", YIELD, RAINFALL, PESTICIDES]
    return pd.read_csv(DATA_PATH, usecols=columns).drop_duplicates()


@st.cache_data
def hero_html():
    # The original photo is 3 MB, so send the browser a smaller copy.
    buffer = BytesIO()
    with Image.open(HERO_PATH) as photo:
        photo.draft("RGB", (1600, 1600))
        photo.thumbnail((1600, 1600))
        photo.crop((0, 330, 1600, 1000)).save(buffer, "JPEG", quality=78)
    image = base64.b64encode(buffer.getvalue()).decode()
    return f"""
    <div style="border-radius:18px; padding:64px 40px; margin-bottom:12px;
                background:linear-gradient(90deg, rgba(6,18,30,.92), rgba(6,18,30,.45)),
                           url(data:image/jpeg;base64,{image}) center / cover;">
      <div style="font-size:3rem; font-weight:800; line-height:1.1; color:#fff;">
        YieldSense <span style="color:#28E0B5;">AI</span></div>
      <div style="font-size:1.25rem; margin-top:14px; color:#DCE3EA;">
        Estimate crop yield from country, crop, rainfall and pesticide use.</div>
    </div>
    """


def predict_yield(model, area, item, rainfall, pesticides):
    features = pd.DataFrame(
        [{"Area": area, "Item": item, RAINFALL: rainfall, PESTICIDES: pesticides}]
    )
    return float(model.predict(features)[0])


model = load_model()
history = load_history()

# The choices come from the model itself, so they always match its training data.
encoder = model.named_steps["preprocess"].named_transformers_["categories"]
areas, items = (list(values) for values in encoder.categories_)

st.html(hero_html())
st.subheader("Crop yield prediction")

left, right = st.columns(2)
area = left.selectbox("Country", areas, index=areas.index("India") if "India" in areas else 0)
item = right.selectbox("Crop", items, index=items.index("Wheat") if "Wheat" in items else 0)

# Start from the country's most recent figures. The country is part of each key,
# so choosing another country loads that country's figures.
country = history[history["Area"] == area].sort_values("Year")
latest = country.iloc[-1]
left, right = st.columns(2)  # a new row keeps the field order right on phones
rainfall = left.number_input(
    "Average rainfall (mm/year)",
    min_value=0.0,
    value=float(latest[RAINFALL]),
    step=50.0,
    key=f"rainfall_{area}",
)
pesticides = right.number_input(
    "Pesticides (tonnes, whole country)",
    min_value=0.0,
    value=float(latest[PESTICIDES]),
    step=100.0,
    key=f"pesticides_{area}",
)
st.caption(f"Rainfall and pesticides start at the {latest['Year']} figures for {area}.")

if st.button("Predict yield", type="primary", width="stretch"):
    prediction = predict_yield(model, area, item, rainfall, pesticides)
    records = country[country["Item"] == item]

    with st.container(border=True):
        result, recorded = st.columns(2)
        result.metric("Estimated yield", f"{prediction / HG_PER_TONNE:,.2f} t/ha")
        result.caption(f"{prediction:,.0f} hg/ha")
        if not records.empty:
            last = records.iloc[-1]
            recorded.metric(
                f"Recorded in {last['Year']}", f"{last[YIELD] / HG_PER_TONNE:,.2f} t/ha"
            )
            recorded.caption(f"{last[YIELD]:,.0f} hg/ha")

    if records.empty:
        st.warning(
            f"The training data has no {item} records for {area}, "
            "so treat this estimate as a rough guess."
        )

st.subheader("How it works")
steps = [
    ("1. Enter details", "Choose a country and crop, then adjust rainfall and pesticide use."),
    ("2. Model prediction", "A trained Extra Trees model estimates the yield from your inputs."),
    ("3. View the result", "See the estimate next to the latest recorded yield, if there is one."),
]
for column, (title, text) in zip(st.columns(3), steps):
    with column.container(border=True):
        st.markdown(f"**{title}**")
        st.write(text)

with st.expander("About this estimate"):
    st.markdown(
        """
- The model is an Extra Trees regressor trained on country-level records from 1990 to 2013.
- The estimate depends mostly on the country and crop.
- The data has a single rainfall value per country, so changing the rainfall
  does not reliably show how rain affects yield.
        """
    )

st.caption("Developed by Group 16")
