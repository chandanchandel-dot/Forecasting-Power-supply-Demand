"""
P679 — PJM West Hourly Energy Consumption Forecast
FULLY STATIC Streamlit App — zero runtime training, all outputs pre-computed
Light Theme · Page-Turn UI · Blurred Energy Backgrounds
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import json, os

st.set_page_config(
    page_title="PJM Energy Forecast · P679",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────
# LOAD NOTEBOOK IMAGES
# ─────────────────────────────────────────────────────────
@st.cache_data
def load_images():
    path = os.path.join(os.path.dirname(__file__), "images.json")
    with open(path, "r") as f:
        return json.load(f)

IMG = load_images()

# ─────────────────────────────────────────────────────────
# PRE-COMPUTED DATA
# ─────────────────────────────────────────────────────────
METRICS = dict(MAE=59.67, RMSE=78.18, R2=0.9938, MAPE=1.045)

TRAIN_LOSS = [0.00317,0.000517,0.000338,0.000283,0.000255,0.000235,
              0.000218,0.000205,0.000195,0.000185,0.000176,0.000168,
              0.000164,0.000164,0.000157,0.000153,0.00015,0.000147,0.000146,0.000141]
VAL_LOSS   = [0.00042,0.000245,0.000164,0.000115,0.000145,0.00012,
              0.000114,0.000156,0.000135,0.000122,0.000111,8.9e-05,
              8.4e-05,8.1e-05,8.3e-05,8.3e-05,8.9e-05,8.1e-05,6.9e-05,6.8e-05]

ACTUAL = [4676,4461,4308,4250,4256,4437,4660,4915,5094,5345,
          5686,5938,6105,6193,6257,6297,6369,6301,6257,6090]
PRED   = [4689.7,4439,4308,4219.3,4270.8,4466.7,4766.8,4899.6,5076.3,5294.2,
          5565.8,5872.8,6098.3,6265.9,6279.3,6285.7,6350.2,6390.8,6159.9,6094.4]

FORECAST_RAW = [
5117.0,4909.8,4775.4,4699.1,4732.6,4963.5,5330.3,5613.8,5780.6,5952.3,6105.0,6167.8,
6209.3,6283.0,6320.8,6307.7,6322.8,6339.1,6260.2,6154.4,6072.5,5835.9,5415.5,4994.1,
4676.0,4491.0,4374.7,4325.7,4356.4,4459.8,4629.4,4864.5,5137.2,5375.4,5527.0,5607.0,
5654.9,5687.7,5708.7,5733.8,5782.5,5845.6,5884.2,5859.6,5740.9,5509.8,5188.3,4826.5,
4537.0,4375.4,4293.6,4269.9,4301.2,4391.0,4562.0,4817.2,5093.9,5307.4,5437.0,5514.3,
5563.9,5593.3,5618.1,5665.5,5746.9,5841.8,5912.0,5909.4,5785.0,5532.9,5203.8,4847.8,
4584.5,4449.1,4411.5,4411.2,4486.6,4776.5,5240.1,5560.9,5677.8,5784.6,5883.1,5894.9,
5885.4,5913.7,5912.5,5872.6,5907.8,6003.1,6001.1,5923.1,5814.6,5530.5,5101.5,4706.3,
4431.3,4278.8,4204.6,4176.0,4263.7,4601.4,5075.8,5332.1,5382.1,5438.4,5489.9,5476.2,
5458.5,5468.4,5446.9,5411.2,5457.1,5548.2,5567.6,5549.4,5477.5,5206.2,4814.4,4455.8,
4195.6,4054.3,3990.5,3966.5,4055.1,4397.8,4874.4,5112.2,5136.8,5172.0,5205.0,5176.8,
5146.2,5139.0,5099.5,5049.8,5079.1,5154.4,5181.1,5194.6,5153.8,4907.5,4545.3,4215.5,
3975.6,3846.4,3789.7,3768.8,3860.8,4207.4,4680.5,4907.4,4924.0,4951.4,4973.7,4937.2,
4898.5,4876.8,4822.8,4761.8,4769.1,4814.8,4837.4,4879.1,4869.9,4649.6,4316.0,4009.7,
3785.7,3665.8,3613.8,3593.9,3686.6,4030.2,4494.2,4716.6,4737.2,4767.1,4786.1,4745.1,
4701.0,4669.1,4605.7,4536.8,4523.2,4535.9,4544.6,4605.7,4628.8,4436.9,4128.7,3841.4,
3614.1,3525.8,3496.4,3519.4,3613.5,3769.3,3973.0,4206.1,4420.4,4551.3,4584.5,4560.1,
4518.0,4471.8,4423.8,4391.6,4412.8,4514.3,4667.3,4776.0,4749.1,4581.0,4332.2,4059.2,
3855.3,3758.9,3735.5,3763.2,3847.6,3993.3,4219.2,4500.0,4730.6,4832.1,4833.3,4796.0,
4748.3,4690.8,4632.5,4611.7,4682.3,4863.9,5084.2,5196.0,5113.3,4885.5,4603.4,4315.2,
4118.7,4030.2,4029.1,4055.8,4176.2,4569.8,5115.0,5350.2,5315.5,5293.2,5279.3,5215.4,
5153.3,5110.7,5029.6,4947.3,4997.1,5162.7,5277.6,5306.6,5219.4,4928.5,4555.4,4231.4,
4005.2,3890.1,3851.2,3844.5,3956.9,4360.9,4888.7,5078.7,5021.1,4989.3,4967.2,4902.9,
4844.5,4799.5,4720.0,4649.9,4689.2,4806.4,4899.8,4967.0,4925.1,4667.0,4328.9,4028.7,
3813.9,3705.0,3669.0,3660.5,3766.9,4156.5,4668.2,4860.0,4815.6,4794.0,4776.4,4714.1,
4656.0,4607.6,4525.7,4450.9,4463.1,4534.0,4605.7,4695.1,4690.3,4460.8,4145.1,3860.3,
3656.1,3551.6,3515.7,3504.8,3607.5,3984.0,4480.1,4679.9,4657.3,4652.9,4643.7,4584.8,
4527.5,4477.0,4394.6,4316.8,4305.4,4332.6,4377.1,4479.2,4508.4,4306.2,4008.1,3734.0,
3536.9,3434.6,3397.0,3383.1,3481.5,3841.5,4317.5,4526.0,4529.3,4545.7,4547.6,4492.9,
4436.6,4385.5,4304.4,4226.3,4197.9,4189.1,4203.2,4305.9,4365.0,4191.5,3908.9,3643.2,
3432.3,3358.0,3340.7,3372.1,3472.7,3633.8,3841.3,4077.3,4293.7,4423.0,4448.7,4412.8,
4358.3,4301.4,4243.5,4197.2,4198.4,4285.6,4448.1,4589.5,4594.5,4444.9,4206.7,3942.4,
3748.7,3658.0,3638.9,3669.1,3756.5,3906.6,4141.5,4436.3,4675.6,4771.8,4758.6,4705.4,
4644.1,4575.5,4503.9,4462.8,4511.7,4690.9,4940.1,5088.8,5023.3,4797.7,4516.2,4231.3,
4041.1,3954.3,3952.0,3976.1,4098.0,4508.7,5078.3,5310.9,5257.8,5219.6,5191.6,5118.8,
5051.4,4999.9,4906.8,4812.7,4850.3,5012.8,5149.0,5208.6,5131.3,4837.6,4469.1,4151.3,
3930.1,3817.6,3780.7,3773.6,3885.4,4296.7,4837.0,5025.5,4958.6,4918.9,4889.7,4820.7,
4758.7,4707.4,4620.6,4543.7,4573.5,4683.2,4784.8,4872.0,4841.1,4585.4,4253.1,3958.3,
3748.6,3642.6,3608.7,3600.1,3706.3,4099.5,4616.9,4808.1,4760.5,4736.3,4715.2,4650.3,
4590.0,4537.4,4451.3,4373.1,4378.4,4440.4,4514.0,4617.4,4623.0,4397.3,4086.8,3806.1,
3605.7,3503.5,3469.2,3458.2,3560.5,3938.1,4436.0,4636.2,4613.9,4609.8,4599.4,4539.2,
4480.6,4427.4,4342.7,4263.6,4247.8,4267.4,4310.4,4421.2,4459.6,4261.5,3967.4,3696.0,
3501.6,3400.8,3364.3,3350.3,3448.2,3807.8,4283.5,4492.5,4497.6,4515.8,4517.9,4462.7,
4405.7,4352.9,4270.7,4192.4,4161.6,4147.4,4158.7,4265.9,4331.9,4162.6,3882.8,3618.9,
3409.4,3336.2,3319.8,3351.5,3452.1,3613.0,3820.1,4056.3,4274.4,4406.1,4433.2,4397.3,
4342.4,4285.1,4226.9,4179.5,4177.3,4260.1,4421.0,4566.2,4577.0,4430.8,4193.8,3929.7,
3736.4,3645.6,3626.2,3656.0,3742.9,3892.5,4127.4,4424.2,4666.8,4765.1,4751.9,4698.0,
4636.0,4567.1,4495.0,4451.7,4496.4,4672.0,4922.8,5077.2,5015.4,4790.2,4507.9,4222.4,
4031.9,3944.4,3941.3,3964.3,4085.4,4496.6,5069.0,5303.8,5251.0,5212.6,5184.2,5111.1,
5043.6,4992.0,4898.4,4803.1,4837.9,4997.6,5135.0,5199.0,5124.0,4829.9,4461.0,4143.0,
3921.7,3809.1,3771.9,3764.3,3875.4,4286.5,4828.1,5018.0,4951.6,4912.3,4883.3,4814.3,
4752.3,4700.9,4613.9,4536.4,4564.6,4672.1,4773.6,4863.1,4834.2,4578.8,4246.4,3951.6,
3742.1,3636.0,3602.0,3593.2,3699.0,4091.9,4609.5,4801.6,4754.8,4731.1,4710.2,4645.5,
4585.3,4532.6,4446.4,4368.1,4372.5,4432.9,4505.9,4610.6,4617.7,4392.5,4082.2,3801.4,
3601.2,3499.0,3464.6,3453.5,3555.5,3932.7,4430.6,4631.2,4609.6,4606.1,4596.0,4536.0,
4477.4,4424.2,4339.5,4260.4,4244.2,4262.8,4305.1,4416.5,4455.9,4258.5,3964.5,3693.2,
3498.8,3398.0,3361.5,3347.4,3445.1,3804.3,4279.8,4489.1,4494.7,4513.4,4515.8,4460.8,
4403.8,4351.0,4268.9,4190.6,4159.6,4144.8,4155.6,4262.9,4329.6,4160.8,3881.2,3617.3,
3409.9,3328.9,3305.3,3332.9,3432.3,3593.4,3801.5,4041.5,4267.4,4407.8,4441.9,4412.3,
4364.2,4312.9,4256.7,4207.0,4204.2,4295.2,4469.3,4616.7,4613.7,4451.1,4203.7,3933.8
]

FORECAST_DATES = pd.date_range("2018-08-03 01:00:00", periods=720, freq="h")
forecast_df = pd.DataFrame({"MW": FORECAST_RAW}, index=FORECAST_DATES)

BG = {
    "overview": "https://images.unsplash.com/photo-1473341304170-971dccb5ac1e?w=1400&q=60",
    "forecast": "https://images.unsplash.com/photo-1548337138-e87d889cc369?w=1400&q=60",
    "patterns": "https://images.unsplash.com/photo-1466611653911-95081537e5b7?w=1400&q=60",
    "report":   "https://images.unsplash.com/photo-1504711434969-e33886168f5c?w=1400&q=60",
}

# ─────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,600;0,700;1,400&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:#f7f4ef;}
[data-testid="stSidebar"]{background:#1a1a2e;border-right:none;}
[data-testid="stSidebar"] *{color:#c8d0e0!important;}
.sb-logo{padding:1.6rem 1.2rem 0.4rem;border-bottom:1px solid rgba(255,255,255,0.08);margin-bottom:1.2rem;}
.sb-title{font-family:'Cormorant Garamond',serif;font-size:1.35rem;font-weight:700;color:#f0e6d3!important;letter-spacing:.04em;}
.sb-sub{font-size:.68rem;color:#6a7a9a!important;letter-spacing:.14em;text-transform:uppercase;margin-top:.2rem;}
.sb-nav-label{font-size:.62rem;color:#4a5568!important;letter-spacing:.15em;text-transform:uppercase;padding:0 1.2rem;margin:1.2rem 0 .4rem;}
.sb-stat{margin:.3rem 1rem;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.07);border-radius:6px;padding:.7rem .9rem;}
.sb-stat-val{font-family:'Cormorant Garamond',serif;font-size:1.3rem;font-weight:700;color:#e8c97a!important;}
.sb-stat-label{font-size:.68rem;color:#6a7a9a!important;letter-spacing:.08em;text-transform:uppercase;}
.stButton>button{background:transparent!important;border:none!important;border-left:2px solid transparent!important;
  color:#8898b8!important;font-size:.83rem!important;width:100%!important;text-align:left!important;
  padding:.55rem 1.2rem!important;border-radius:0!important;transition:all .2s!important;margin:0!important;}
.stButton>button:hover{background:rgba(255,255,255,.05)!important;border-left-color:#e8c97a!important;color:#f0e6d3!important;}
.hero{width:100%;height:210px;border-radius:12px;overflow:hidden;position:relative;margin-bottom:1.8rem;}
.hero-bg{position:absolute;inset:0;background-size:cover;background-position:center;filter:blur(3px) brightness(.5);transform:scale(1.05);}
.hero-ov{position:absolute;inset:0;background:linear-gradient(135deg,rgba(26,26,46,.75),rgba(15,30,55,.45));}
.hero-ct{position:relative;z-index:2;height:100%;display:flex;flex-direction:column;justify-content:center;padding:0 2.5rem;}
.eyebrow{font-size:.68rem;letter-spacing:.22em;text-transform:uppercase;color:#e8c97a;margin-bottom:.5rem;font-weight:500;}
.h-title{font-family:'Cormorant Garamond',serif;font-size:2.2rem;font-weight:700;color:#f5f0e8;line-height:1.15;margin:0 0 .4rem;}
.h-sub{font-size:.82rem;color:rgba(200,210,230,.75);}
.kpi-row{display:flex;gap:1rem;margin-bottom:1.5rem;flex-wrap:wrap;}
.kpi-card{flex:1;min-width:120px;background:#fff;border:1px solid #e8e4dc;border-radius:10px;padding:1.1rem 1.2rem;
  box-shadow:0 1px 4px rgba(0,0,0,.04);position:relative;overflow:hidden;}
.kpi-card::after{content:'';position:absolute;bottom:0;left:0;right:0;height:3px;background:linear-gradient(90deg,#e8c97a,#f0a843);}
.kpi-val{font-family:'Cormorant Garamond',serif;font-size:1.9rem;font-weight:700;color:#1a1a2e;line-height:1;}
.kpi-label{font-size:.68rem;color:#8898a8;letter-spacing:.1em;text-transform:uppercase;margin-top:.35rem;}
.kpi-sub{font-size:.75rem;color:#2e7d32;margin-top:.2rem;font-weight:500;}
.sec-h{font-family:'Cormorant Garamond',serif;font-size:1.35rem;font-weight:700;color:#1a1a2e;margin:1.5rem 0 .2rem;}
.sec-rule{height:2px;background:linear-gradient(90deg,#e8c97a,transparent);border:none;margin-bottom:.9rem;}
.interp{background:linear-gradient(135deg,#fffdf7,#fef9ec);border:1px solid #e8d98a;border-left:4px solid #e8c97a;
  border-radius:0 8px 8px 0;padding:.9rem 1.2rem;margin:.6rem 0 1.2rem;font-size:.82rem;color:#5a4a1a;line-height:1.6;}
.nb-img{width:100%;border-radius:8px;border:1px solid #e8e4dc;box-shadow:0 1px 4px rgba(0,0,0,.06);margin-bottom:.4rem;}
.insight{background:#fff;border:1px solid #e8e4dc;border-radius:10px;padding:1rem 1.2rem;
  margin-bottom:.6rem;display:flex;gap:.8rem;box-shadow:0 1px 3px rgba(0,0,0,.03);}
.i-icon{font-size:1.3rem;flex-shrink:0;}
.i-title{font-size:.82rem;font-weight:600;color:#1a1a2e;margin-bottom:.2rem;}
.i-body{font-size:.79rem;color:#6a7a9a;line-height:1.55;}
.report-table{background:#fff;border:1px solid #e8e4dc;border-radius:10px;overflow:hidden;margin-bottom:1rem;}
.report-row{display:flex;justify-content:space-between;padding:.55rem 1rem;border-bottom:1px solid #f0ede8;font-size:.83rem;}
.report-row:last-child{border-bottom:none;}
.rk{color:#8898a8;}
.rv{color:#1a1a2e;font-weight:500;font-family:'JetBrains Mono',monospace;font-size:.78rem;}
#MainMenu,footer,header{visibility:hidden;}
.stTabs [data-baseweb="tab-list"]{gap:0;border-bottom:2px solid #e8e4dc;background:transparent;}
.stTabs [data-baseweb="tab"]{font-size:.8rem;font-weight:500;color:#8898a8;padding:.6rem 1.2rem;
  border-bottom:2px solid transparent;margin-bottom:-2px;background:transparent;}
.stTabs [aria-selected="true"]{color:#1a1a2e!important;border-bottom-color:#e8c97a!important;}
::-webkit-scrollbar{width:5px;}
::-webkit-scrollbar-track{background:#f7f4ef;}
::-webkit-scrollbar-thumb{background:#d8d0c0;border-radius:3px;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# PLOTLY THEME
# ─────────────────────────────────────────────────────────
PL = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fafaf8",
    font=dict(family="Inter,sans-serif", color="#4a5568", size=11),
    title_font=dict(family="Cormorant Garamond,serif", color="#1a1a2e", size=16),
    xaxis=dict(gridcolor="#eeebe5", linecolor="#d8d0c0", tickcolor="#d8d0c0"),
    yaxis=dict(gridcolor="#eeebe5", linecolor="#d8d0c0", tickcolor="#d8d0c0"),
    legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor="#e8e4dc", borderwidth=1),
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#1a1a2e", bordercolor="#e8c97a", font_color="#f5f0e8"),
    margin=dict(l=40, r=20, t=50, b=40),
)
AMBER = "#e8c97a"; NAVY = "#1a1a2e"; TEAL = "#2a9d8f"; CORAL = "#e76f51"; STEEL = "#457b9d"

# ─────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────
PAGES = ["Overview", "30-Day Forecast", "Consumption Patterns", "Model Report"]
ICONS = ["🏛", "📈", "🔍", "📋"]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]

# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────
def hero(bg, ey, ti, su):
    st.markdown(
        f'<div class="hero">'
        f'<div class="hero-bg" style="background-image:url(\'{bg}\');"></div>'
        f'<div class="hero-ov"></div>'
        f'<div class="hero-ct">'
        f'<div class="eyebrow">{ey}</div>'
        f'<div class="h-title">{ti}</div>'
        f'<div class="h-sub">{su}</div>'
        f'</div></div>', unsafe_allow_html=True)

def kpi(val, label, sub="", color="#2e7d32"):
    return (f'<div class="kpi-card">'
            f'<div class="kpi-val">{val}</div>'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-sub" style="color:{color}">{sub}</div>'
            f'</div>')

def sec(t):
    st.markdown(f'<div class="sec-h">{t}</div><hr class="sec-rule">', unsafe_allow_html=True)

def interp(t):
    st.markdown(f'<div class="interp">💡 {t}</div>', unsafe_allow_html=True)

def nb_img(key, cap=""):
    b64 = IMG.get(key, "")
    st.markdown(
        f'<img src="data:image/png;base64,{b64}" class="nb-img" alt="{cap}">',
        unsafe_allow_html=True)
    if cap:
        st.markdown(
            f'<div style="font-size:.72rem;color:#8898a8;text-align:center;margin-top:.2rem;">'
            f'{cap}</div>', unsafe_allow_html=True)

def insight(icon, title, body):
    st.markdown(
        f'<div class="insight"><div class="i-icon">{icon}</div><div>'
        f'<div class="i-title">{title}</div>'
        f'<div class="i-body">{body}</div>'
        f'</div></div>', unsafe_allow_html=True)

def report_table(rows):
    inner = "".join(
        f'<div class="report-row"><span class="rk">{k}</span>'
        f'<span class="rv">{v}</span></div>'
        for k, v in rows)
    st.markdown(f'<div class="report-table">{inner}</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="sb-logo">'
        '<span style="font-size:1.8rem">⚡</span>'
        '<div class="sb-title">PJM West Forecast</div>'
        '<div class="sb-sub">Project P679 · 2002–2018</div>'
        '</div>', unsafe_allow_html=True)

    st.markdown('<div class="sb-nav-label">Navigation</div>', unsafe_allow_html=True)
    for icon, pg in zip(ICONS, PAGES):
        if st.button(f"{icon}  {pg}", key=f"nav_{pg}"):
            st.session_state.page = pg
            st.rerun()

    st.markdown(
        '<div class="sb-nav-label" style="margin-top:1.2rem;">Model Performance</div>',
        unsafe_allow_html=True)
    st.markdown(
        f'<div class="sb-stat"><div class="sb-stat-val">{METRICS["MAPE"]:.2f}%</div>'
        f'<div class="sb-stat-label">MAPE · Test Year</div></div>'
        f'<div class="sb-stat"><div class="sb-stat-val">{METRICS["R2"]:.4f}</div>'
        f'<div class="sb-stat-label">R² Score</div></div>'
        f'<div class="sb-stat"><div class="sb-stat-val">143,202</div>'
        f'<div class="sb-stat-label">Hourly Records</div></div>'
        f'<div class="sb-stat"><div class="sb-stat-val">Apr 2002–Aug 2018</div>'
        f'<div class="sb-stat-label">Dataset Range</div></div>',
        unsafe_allow_html=True)
    st.markdown(
        '<div style="color:#3a4a5a;font-size:.65rem;text-align:center;margin-top:1.5rem;">'
        '© 2026 · Group 6 · P679</div>', unsafe_allow_html=True)

page = st.session_state.page

# ══════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════
if page == "Overview":
    hero(BG["overview"],
         "P679 · PJM Interconnection · Eastern USA",
         "Electricity Demand Intelligence",
         "LSTM forecasting · 143,202 hourly records · PJM West · 2002–2018")

    st.markdown(
        '<div class="kpi-row">'
        + kpi("143,202", "Hourly Records", "Apr 2002–Aug 2018")
        + kpi("5,602 MW", "Average Load", "PJM West region")
        + kpi("9,594 MW", "Peak Demand", "All-time high")
        + kpi("1.04%", "LSTM MAPE", "Test year")
        + kpi("0.9938", "R² Score", "Excellent fit")
        + '</div>', unsafe_allow_html=True)

    sec("16-Year Load History")
    nb_img("full_history", "PJM West Hourly Power Demand · 2002–2018")
    interp("The dataset captures 16 years of hourly electricity consumption across PJM West — "
           "one of the largest grid operators in the USA. Clear seasonal cycling is visible, "
           "with summer and winter peaks alternating yearly. A gradual post-2008 decline in mean "
           "load reflects both economic contraction and improving energy efficiency.")

    sec("Key Observations")
    c1, c2 = st.columns(2)
    with c1:
        insight("❄️", "Bimodal Seasonal Peaks",
                "Winter (Jan–Feb) heating loads and Summer (Jul–Aug) cooling loads drive two annual "
                "demand peaks. Spring and fall are the most efficient low-demand periods.")
        insight("🕐", "Evening Peak Hours",
                "Daily load peaks 16:00–20:00 driven by residential demand. A secondary morning "
                "ramp (07:00–09:00) reflects commercial and industrial activity.")
    with c2:
        insight("📉", "Post-2008 Decline",
                "Mean annual load fell after 2008 due to the recession impact on industrial "
                "consumption and long-term energy efficiency improvements.")
        insight("🤖", "LSTM Performance",
                f"MAPE {METRICS['MAPE']:.2f}% and R² {METRICS['R2']:.4f} on the unseen test "
                "year — capturing daily cycles and seasonal swings with a 168h lookback window.")

# ══════════════════════════════════════════════════════════
# PAGE 2 — 30-DAY FORECAST
# ══════════════════════════════════════════════════════════
elif page == "30-Day Forecast":
    hero(BG["forecast"],
         "Chapter II · Deep Learning Forecast",
         "30-Day Ahead Energy Forecast",
         "Rolling LSTM · Dynamic calendar features · Aug 3 – Sep 2, 2018")

    fv = forecast_df["MW"]
    daily_fc = forecast_df.resample("D").mean()

    st.markdown(
        '<div class="kpi-row">'
        + kpi(f"{fv.max():,.0f} MW", "Peak Forecast", "Aug 3–6 summer peak")
        + kpi(f"{fv.min():,.0f} MW", "Minimum Forecast", "Overnight low")
        + kpi(f"{fv.mean():,.0f} MW", "30-Day Avg", "Overall mean")
        + kpi(f"{fv.max()-fv.min():,.0f} MW", "Swing Range", "Peak − min")
        + '</div>', unsafe_allow_html=True)

    sec("Forecast vs 2017 & 2018 Actuals")
    nb_img("forecast_plot",
           "Monthly Average: 2017 vs 2018 vs 30-Day LSTM Forecast (from notebook)")
    interp("The LSTM forecast (green dashed) picks up in August — a high-demand summer month. "
           "The forecast aligns with the seasonal level of 2017 and 2018 August actuals, "
           "confirming the model has learned the correct seasonal amplitude.")

    sec("Interactive Hourly Forecast")
    days = st.slider("Show days", 1, 30, 30)
    fc_trim = forecast_df.iloc[:days * 24]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fc_trim.index, y=fc_trim["MW"],
        mode="lines", line=dict(color=TEAL, width=1.3),
        fill="tozeroy", fillcolor="rgba(42,157,143,0.07)",
        name="Hourly Forecast"))
    fig.update_layout(**PL, title=f"LSTM Hourly Forecast · {days} Days",
                      xaxis_title="Date", yaxis_title="MW", height=320)
    st.plotly_chart(fig, use_container_width=True)

    sec("Daily Average")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=daily_fc.index, y=daily_fc["MW"],
        marker_color=AMBER, opacity=0.85,
        text=[f"{v:,.0f}" for v in daily_fc["MW"]],
        textposition="outside", textfont=dict(color=NAVY, size=9)))
    fig2.update_layout(**PL, title="Daily Average Forecasted MW",
                       xaxis_title="Date", yaxis_title="MW", height=300)
    st.plotly_chart(fig2, use_container_width=True)
    interp("Daily averages reveal clear weekday/weekend variation. The first week (Aug 3–6) shows "
           "the strongest demand consistent with mid-summer peak conditions, before tapering "
           "gradually through late August as temperatures ease.")

    sec("Export Forecast Data")
    dl = fc_trim.reset_index()
    dl.columns = ["Datetime", "Forecasted_PJMW_MW"]
    st.dataframe(dl, use_container_width=True, hide_index=True, height=200)
    st.download_button("⬇ Download CSV", dl.to_csv(index=False),
                       "pjm_lstm_forecast.csv", "text/csv")

# ══════════════════════════════════════════════════════════
# PAGE 3 — CONSUMPTION PATTERNS
# ══════════════════════════════════════════════════════════
elif page == "Consumption Patterns":
    hero(BG["patterns"],
         "Chapter III · Exploratory Analysis",
         "Consumption Patterns",
         "Yearly · Monthly · Weekly · Daily — actual EDA charts from your notebook")

    tab_yr, tab_mo, tab_wk, tab_hr = st.tabs([
        "📆 Yearly", "📅 Monthly", "🗓 Day of Week", "🕐 Hour of Day"])

    with tab_yr:
        sec("Annual Load Trend · 2002–2018")
        nb_img("yearly_trend", "Average MW per Year")
        interp("Annual mean load peaked around 2006–2008 and declined since. The 2008 financial "
               "crisis caused a step-down in industrial consumption. Efficiency improvements have "
               "kept it from recovering to pre-crisis highs.")
        sec("Monthly × Yearly Heatmap")
        nb_img("monthly_yearly", "Monthly Average MW by Year — each line is one year")
        interp("Every year follows a bimodal pattern — summer and winter peaks with spring/fall "
               "valleys. Years with warmer summers correlate with higher annual totals.")
        sec("24-Hour Rolling Mean Trend")
        nb_img("rolling_mean", "24h Rolling Mean of PJMW_MW")
        interp("The 24-hour rolling mean smooths intra-day noise, revealing the multi-year trend. "
               "The post-2008 decline and subsequent plateau are clearly visible.")

    with tab_mo:
        sec("Average Load by Month")
        nb_img("monthly_avg", "Average PJMW_MW per Calendar Month")
        interp("January and February carry peak winter heating loads. July and August carry peak "
               "summer cooling loads. April and October are the most efficient months.")
        sec("Load Distribution by Month")
        nb_img("boxplot_month", "Monthly Boxplot — spread shows variance within each month")
        interp("Summer months (Jun–Aug) show high variance — extreme heat waves spike demand "
               "significantly above the median. Winter months are more consistent due to "
               "predictable heating schedules.")

    with tab_wk:
        sec("Average Load by Day of Week")
        nb_img("dayofweek_avg", "Average PJMW_MW per Day of Week")
        interp("Weekdays consume 8–12% more power than weekends, driven by industrial and "
               "commercial loads going offline Saturday–Sunday. This is captured as the "
               "'IsWeekend' binary feature in the LSTM model.")

    with tab_hr:
        sec("Average Load by Hour of Day")
        nb_img("hourly_avg", "Average PJMW_MW per Hour")
        interp("Demand troughs overnight (01:00–05:00) at baseload levels. A sharp morning ramp "
               "(06:00–09:00) reflects commercial load. The broad evening peak (16:00–20:00) "
               "is the residential surge as households return home.")
        sec("Load Distribution by Hour")
        nb_img("boxplot_hour", "Hourly Boxplot — shows spread and outliers per hour")
        interp("Afternoon–evening hours (14:00–19:00) show the widest spread. On summer "
               "afternoons, air conditioning causes extreme spikes visible as outliers above "
               "the box — exactly what makes time-series forecasting challenging.")
        sec("Overall Distribution")
        nb_img("distribution", "Histogram + KDE of PJMW_MW values")
        interp("Roughly bell-shaped with a slight right skew. Most hourly readings fall between "
               "4,500–7,000 MW. The right tail captures summer peak events; left tail captures "
               "weekend/holiday overnight minimums.")

# ══════════════════════════════════════════════════════════
# PAGE 4 — MODEL REPORT
# ══════════════════════════════════════════════════════════
elif page == "Model Report":
    hero(BG["report"],
         "Chapter IV · Model Documentation",
         "LSTM Model — Detailed Report",
         "Architecture · Training · Evaluation · Residual Analysis · P679")

    c1, c2 = st.columns([1.1, 0.9])

    with c1:
        sec("Model Architecture")
        report_table([
            ("Input shape",  "(168, 5) — 168h lookback × 5 features"),
            ("Layer 1",      "LSTM · 64 units · tanh activation"),
            ("Layer 2",      "Dropout · rate = 0.2"),
            ("Layer 3",      "Dense · 32 units"),
            ("Output",       "Dense · 1  (MW prediction)"),
            ("Loss",         "Mean Squared Error (MSE)"),
            ("Optimiser",    "Adam · default lr = 0.001"),
            ("Epochs",       "20"),
            ("Batch size",   "64"),
            ("Val split",    "10% of training data"),
        ])

        sec("Feature Set")
        report_table([
            ("PJMW_MW",    "Target — autoregressive input"),
            ("Hour",       "0–23 · intra-day cycle"),
            ("DayOfWeek",  "0–6 · Mon=0, Sun=6"),
            ("Month",      "1–12 · seasonal signal"),
            ("IsWeekend",  "0 / 1 · binary weekday flag"),
        ])

        sec("Train / Test Split")
        report_table([
            ("Strategy",   "Last 12 months as test (no shuffle)"),
            ("Train end",  "2017-08-09"),
            ("Test start", "2017-08-10 01:00:00"),
            ("Lookback",   "168 hours (1 full week)"),
            ("Scaler",     "MinMaxScaler · fit on train only"),
        ])

    with c2:
        sec("Evaluation Metrics")
        st.markdown(
            '<div class="kpi-row" style="flex-direction:column;gap:.6rem;">'
            + kpi(f"{METRICS['MAE']:.2f} MW", "Mean Absolute Error",
                  "Avg hourly error", "#1565c0")
            + kpi(f"{METRICS['RMSE']:.2f} MW", "Root Mean Squared Error",
                  "Penalises large errors", "#1565c0")
            + kpi(f"{METRICS['MAPE']:.2f}%", "Mean Absolute % Error",
                  "Main accuracy metric", "#2e7d32")
            + kpi(f"{METRICS['R2']:.4f}", "R² Score",
                  "Variance explained", "#2e7d32")
            + '</div>', unsafe_allow_html=True)

        sec("Training Loss — 20 Epochs")
        fig = go.Figure()
        epochs = list(range(1, 21))
        fig.add_trace(go.Scatter(x=epochs, y=TRAIN_LOSS, mode="lines+markers",
            name="Train Loss", line=dict(color=AMBER, width=2),
            marker=dict(size=5, color=AMBER)))
        fig.add_trace(go.Scatter(x=epochs, y=VAL_LOSS, mode="lines+markers",
            name="Val Loss", line=dict(color=STEEL, width=2, dash="dot"),
            marker=dict(size=5, color=STEEL)))
        fig.update_layout(**PL, title="MSE Loss per Epoch",
                          xaxis_title="Epoch", yaxis_title="MSE",
                          height=250)
        st.plotly_chart(fig, use_container_width=True)
        interp("Train and val loss converge steadily — no overfitting. "
               "Val loss reaches 6.8e-05 by epoch 20, confirming strong generalisation.")

    # Actual vs Predicted
    sec("Actual vs Predicted — First 20 Hours of Test Year (2017-08-10)")
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=list(range(1, 21)), y=ACTUAL,
        mode="lines+markers", name="Actual MW",
        line=dict(color=NAVY, width=2), marker=dict(size=6, color=NAVY)))
    fig3.add_trace(go.Scatter(x=list(range(1, 21)), y=PRED,
        mode="lines+markers", name="LSTM Predicted",
        line=dict(color=AMBER, width=2, dash="dot"),
        marker=dict(size=6, color=AMBER)))
    fig3.update_layout(**PL,
        title="Actual vs LSTM Predicted · 2017-08-10 01:00–20:00",
        xaxis_title="Hour index", yaxis_title="MW", height=320)
    st.plotly_chart(fig3, use_container_width=True)

    # Residuals
    sec("Residual Analysis")
    residuals = [a - p for a, p in zip(ACTUAL, PRED)]
    abs_err   = [abs(r) for r in residuals]
    c1, c2 = st.columns(2)

    with c1:
        fig4 = go.Figure()
        fig4.add_trace(go.Bar(
            x=list(range(1, 21)), y=residuals,
            marker_color=[CORAL if r < 0 else TEAL for r in residuals],
            name="Residual"))
        fig4.add_hline(y=0, line_dash="dash",
                       line_color="rgba(26,26,46,0.3)")
        fig4.update_layout(**PL, title="Residuals (Actual − Predicted)",
            xaxis_title="Hour", yaxis_title="Error (MW)",
            height=280)
        st.plotly_chart(fig4, use_container_width=True)

    with c2:
        fig5 = go.Figure(go.Bar(
            x=list(range(1, 21)), y=abs_err,
            marker_color=AMBER, opacity=0.85))
        fig5.add_hline(y=METRICS["MAE"], line_dash="dash",
            line_color=CORAL, line_width=1.5,
            annotation_text=f"MAE = {METRICS['MAE']:.1f} MW",
            annotation_font_color=CORAL)
        fig5.update_layout(**PL, title="Absolute Error per Hour",
            xaxis_title="Hour", yaxis_title="|Error| (MW)",
            height=280)
        st.plotly_chart(fig5, use_container_width=True)

    interp(f"Residuals are centred near zero with MAE = {METRICS['MAE']:.2f} MW — extremely "
           "low for hourly energy forecasting. The model slightly under-predicts during rapid "
           "morning ramp-up (hours 7–11) and slightly over-predicts during the evening plateau, "
           "common LSTM limitations addressable with attention mechanisms.")