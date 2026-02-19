# app.py
import streamlit as st
import requests
import pandas as pd
from feature_list import ALL_FEATURES, CATEGORICAL_OPTIONS, NUMERICAL_DEFAULTS

# FastAPI endpoint
API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="House Price Predictor - Complete",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Ames House Price Predictor")
st.markdown("### Complete Feature Set - All 80 Features")

# Initialize session state for ALL features
if 'inputs' not in st.session_state:
    # Initialize with default values
    st.session_state.inputs = {}

    # Set default values
    for feature in ALL_FEATURES:
        if feature in NUMERICAL_DEFAULTS:
            st.session_state.inputs[feature] = NUMERICAL_DEFAULTS[feature]
        elif feature in CATEGORICAL_OPTIONS:
            # For categorical, set first non-None option as default
            options = [opt for opt in CATEGORICAL_OPTIONS[feature] if opt is not None]
            st.session_state.inputs[feature] = options[0] if options else None
        else:
            st.session_state.inputs[feature] = None

if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None


# Check API connection
@st.cache_resource
def check_api_connection():
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False


api_connected = check_api_connection()

# Sidebar with status
with st.sidebar:
    st.header("ℹ️ System Status")
    if api_connected:
        st.success("✅ API Connected")
    else:
        st.error("❌ API Not Connected")
        st.info("Run: python api.py")

    st.markdown("---")
    st.markdown(f"### 📊 Features")
    st.markdown(f"Total features: {len(ALL_FEATURES)}")

    st.markdown("---")
    st.markdown("### 📝 Tips")
    st.markdown("""
    - All fields are pre-filled with typical values
    - Modify only what you want to change
    - 'None' options represent absence of feature
    """)

# Create tabs for organized input
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📍 Location",
    "🏠 Structure",
    "🛋️ Interior",
    "🚗 Garage",
    "💰 Sale Info"
])

# Tab 1: Location
with tab1:
    st.subheader("📍 Location Features")
    col1, col2 = st.columns(2)

    with col1:
        st.session_state.inputs['MSSubClass'] = st.number_input("MS SubClass",
                                                                value=st.session_state.inputs['MSSubClass'])
        st.session_state.inputs['MSZoning'] = st.selectbox("MS Zoning", options=CATEGORICAL_OPTIONS['MSZoning'])
        st.session_state.inputs['LotFrontage'] = st.number_input("Lot Frontage",
                                                                 value=st.session_state.inputs['LotFrontage'])
        st.session_state.inputs['LotArea'] = st.number_input("Lot Area", value=st.session_state.inputs['LotArea'])
        st.session_state.inputs['Street'] = st.selectbox("Street", options=CATEGORICAL_OPTIONS['Street'])

        # Alley
        alley_options = ['Pave', 'Grvl', 'None']
        alley_idx = 2 if st.session_state.inputs['Alley'] is None else alley_options.index(
            st.session_state.inputs['Alley'])
        st.session_state.inputs['Alley'] = st.selectbox("Alley", options=alley_options, index=alley_idx)
        if st.session_state.inputs['Alley'] == 'None':
            st.session_state.inputs['Alley'] = None

    with col2:
        st.session_state.inputs['LotShape'] = st.selectbox("Lot Shape", options=CATEGORICAL_OPTIONS['LotShape'])
        st.session_state.inputs['LandContour'] = st.selectbox("Land Contour",
                                                              options=CATEGORICAL_OPTIONS['LandContour'])
        st.session_state.inputs['Utilities'] = st.selectbox("Utilities", options=CATEGORICAL_OPTIONS['Utilities'])
        st.session_state.inputs['LotConfig'] = st.selectbox("Lot Config", options=CATEGORICAL_OPTIONS['LotConfig'])
        st.session_state.inputs['LandSlope'] = st.selectbox("Land Slope", options=CATEGORICAL_OPTIONS['LandSlope'])
        st.session_state.inputs['Neighborhood'] = st.selectbox("Neighborhood",
                                                               options=CATEGORICAL_OPTIONS['Neighborhood'])

# Tab 2: Structure
with tab2:
    st.subheader("🏠 Structural Features")
    col1, col2 = st.columns(2)

    with col1:
        st.session_state.inputs['Condition1'] = st.selectbox("Condition 1", options=CATEGORICAL_OPTIONS['Condition1'])
        st.session_state.inputs['Condition2'] = st.selectbox("Condition 2", options=CATEGORICAL_OPTIONS['Condition2'])
        st.session_state.inputs['BldgType'] = st.selectbox("Building Type", options=CATEGORICAL_OPTIONS['BldgType'])
        st.session_state.inputs['HouseStyle'] = st.selectbox("House Style", options=CATEGORICAL_OPTIONS['HouseStyle'])
        st.session_state.inputs['OverallQual'] = st.slider("Overall Quality", 1, 10,
                                                           st.session_state.inputs['OverallQual'])
        st.session_state.inputs['OverallCond'] = st.slider("Overall Condition", 1, 10,
                                                           st.session_state.inputs['OverallCond'])

    with col2:
        st.session_state.inputs['YearBuilt'] = st.number_input("Year Built", value=st.session_state.inputs['YearBuilt'])
        st.session_state.inputs['YearRemodAdd'] = st.number_input("Year Remodeled",
                                                                  value=st.session_state.inputs['YearRemodAdd'])
        st.session_state.inputs['RoofStyle'] = st.selectbox("Roof Style", options=CATEGORICAL_OPTIONS['RoofStyle'])
        st.session_state.inputs['RoofMatl'] = st.selectbox("Roof Material", options=CATEGORICAL_OPTIONS['RoofMatl'])
        st.session_state.inputs['Exterior1st'] = st.selectbox("Exterior 1st",
                                                              options=CATEGORICAL_OPTIONS['Exterior1st'])
        st.session_state.inputs['Exterior2nd'] = st.selectbox("Exterior 2nd",
                                                              options=CATEGORICAL_OPTIONS['Exterior2nd'])

# Tab 3: Interior
with tab3:
    st.subheader("🛋️ Interior Features")
    col1, col2 = st.columns(2)

    with col1:
        st.session_state.inputs['MasVnrType'] = st.selectbox("Masonry Type",
                                                             options=['BrkFace', 'Stone', 'BrkCmn', 'None'])
        if st.session_state.inputs['MasVnrType'] == 'None':
            st.session_state.inputs['MasVnrType'] = None
        st.session_state.inputs['MasVnrArea'] = st.number_input("Masonry Area",
                                                                value=st.session_state.inputs['MasVnrArea'])
        st.session_state.inputs['ExterQual'] = st.selectbox("Exterior Quality",
                                                            options=CATEGORICAL_OPTIONS['ExterQual'])
        st.session_state.inputs['ExterCond'] = st.selectbox("Exterior Condition",
                                                            options=CATEGORICAL_OPTIONS['ExterCond'])
        st.session_state.inputs['Foundation'] = st.selectbox("Foundation", options=CATEGORICAL_OPTIONS['Foundation'])

    with col2:
        # Basement fields with None options
        bsmt_options = ['Ex', 'Gd', 'TA', 'Fa', 'None']
        st.session_state.inputs['BsmtQual'] = st.selectbox("Basement Quality", options=bsmt_options)
        if st.session_state.inputs['BsmtQual'] == 'None':
            st.session_state.inputs['BsmtQual'] = None

        st.session_state.inputs['BsmtCond'] = st.selectbox("Basement Condition", options=bsmt_options + ['Po'])
        if st.session_state.inputs['BsmtCond'] == 'None':
            st.session_state.inputs['BsmtCond'] = None

        st.session_state.inputs['BsmtExposure'] = st.selectbox("Basement Exposure",
                                                               options=['Gd', 'Av', 'Mn', 'No', 'None'])
        if st.session_state.inputs['BsmtExposure'] == 'None':
            st.session_state.inputs['BsmtExposure'] = None

# Continue with other tabs similarly...

# Predict button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("🏠 Predict House Price",
                               type="primary",
                               width='stretch',  # Fixed deprecated parameter
                               disabled=not api_connected)

if predict_button:
    with st.spinner("Calculating price..."):
        try:
            # Clean the input - convert 'None' strings back to None
            input_data = {}
            for k, v in st.session_state.inputs.items():
                if v == 'None':
                    input_data[k] = None
                else:
                    input_data[k] = v

            # Send to API
            response = requests.post(
                f"{API_URL}/predict",
                json=input_data,
                timeout=10
            )

            if response.status_code == 200:
                result = response.json()
                st.session_state.prediction_result = result

                # Display result
                st.balloons()
                st.success("✅ Prediction Complete!")

                # Show price
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.markdown("---")
                    st.markdown(f"### 🏠 Estimated House Price")
                    st.markdown(f"# {result['formatted_price']}")
                    st.markdown("---")
            else:
                st.error(f"Error: {response.text}")

        except Exception as e:
            st.error(f"Error: {str(e)}")

# Show current input values - FIXED VERSION
with st.expander("📋 View All Input Values"):
    # Create a clean DataFrame with all values as strings
    display_data = []
    for feature, value in st.session_state.inputs.items():
        display_data.append({
            'Feature': feature,
            'Value': str(value) if value is not None else 'None'
        })

    df_display = pd.DataFrame(display_data)
    st.dataframe(df_display, use_container_width=True)  # This will be auto-fixed