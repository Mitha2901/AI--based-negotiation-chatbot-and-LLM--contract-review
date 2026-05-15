mport streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- STREAMLIT UI SETUP ---
st.set_page_config(page_title="AI Crop Recommendation", layout="wide", page_icon="🌾")

# --- DATA GENERATION ---
# Generates a realistic synthetic dataset simulating soil and climate conditions for 5 crops
@st.cache_data
def generate_dataset():
    np.random.seed(42)
    n_samples = 1000

    data = {
        'N': [], 'P': [], 'K': [], 'temperature': [], 
        'humidity': [], 'pH': [], 'rainfall': [], 'label': []
    }

    # Ideal crop conditions approximations
    crop_conditions = {
        'Rice': {'N': (70, 95), 'P': (40, 60), 'K': (35, 45), 'temp': (20, 35), 'hum': (80, 95), 'pH': (5.0, 7.5), 'rain': (150, 300)},
        'Maize': {'N': (60, 100), 'P': (35, 60), 'K': (15, 25), 'temp': (18, 27), 'hum': (50, 70), 'pH': (5.5, 7.5), 'rain': (60, 100)},
        'Groundnut': {'N': (20, 40), 'P': (35, 50), 'K': (30, 45), 'temp': (25, 30), 'hum': (40, 60), 'pH': (6.0, 7.0), 'rain': (50, 75)},
        'Sugarcane': {'N': (110, 150), 'P': (40, 60), 'K': (40, 50), 'temp': (25, 35), 'hum': (70, 85), 'pH': (6.0, 7.5), 'rain': (150, 250)},
        'Millets': {'N': (10, 30), 'P': (10, 30), 'K': (10, 20), 'temp': (25, 35), 'hum': (10, 20), 'pH': (5.5, 7.5), 'rain': (20, 50)}
    }

    # Populate dataset
    for crop, cond in crop_conditions.items():
        for _ in range(n_samples // len(crop_conditions)):
            data['N'].append(np.random.uniform(*cond['N']))
            data['P'].append(np.random.uniform(*cond['P']))
            data['K'].append(np.random.uniform(*cond['K']))
            data['temperature'].append(np.random.uniform(*cond['temp']))
            data['humidity'].append(np.random.uniform(*cond['hum']))
            data['pH'].append(np.random.uniform(*cond['pH']))
            data['rainfall'].append(np.random.uniform(*cond['rain']))
            data['label'].append(crop)

    df = pd.DataFrame(data)
    # Save a copy as CSV per requirements
    df.to_csv("crop_dataset.csv", index=False)
    return df

# --- ECONOMICS & DISEASE MAPPING ---
# Yield in quintals, cost in INR, price in INR/quintal
economics = {
    'Rice': {'yield_range': (20, 25), 'cost': 15000, 'price_range': (2000, 2200), 'markets': 'Local Mandi, Rice Mills'},
    'Maize': {'yield_range': (15, 20), 'cost': 12000, 'price_range': (1800, 2000), 'markets': 'Poultry Feed Industry, Local Mandi'},
    'Groundnut': {'yield_range': (8, 12), 'cost': 14000, 'price_range': (5000, 6500), 'markets': 'Oil Mills, Export Markets'},
    'Sugarcane': {'yield_range': (350, 400), 'cost': 40000, 'price_range': (300, 350), 'markets': 'Sugar Mills, Jaggery Industries'}, 
    'Millets': {'yield_range': (8, 12), 'cost': 8000, 'price_range': (2500, 3500), 'markets': 'Organic Markets, FMCG Companies'}
}

# Rule-based disease mapping table
disease_mapping = {
    'Rice': {
        'risk': 'High risk of Blast and Sheath Blight in high humidity.',
        'chemical': 'Tricyclazole (Blast), Propiconazole (Sheath Blight).',
        'organic': 'Pseudomonas fluorescens seed treatment, Neem oil spray.'
    },
    'Maize': {
        'risk': 'Fall Armyworm, Leaf Blight.',
        'chemical': 'Spinetoram (FAW), Mancozeb (Blight).',
        'organic': 'Neem Seed Kernel Extract (NSKE), Trichogramma release.'
    },
    'Groundnut': {
        'risk': 'Tikka Disease, Root Rot.',
        'chemical': 'Chlorothalonil (Tikka), Carbendazim (Root Rot).',
        'organic': 'Trichoderma viride soil application, crop rotation.'
    },
    'Sugarcane': {
        'risk': 'Red Rot, Early Shoot Borer.',
        'chemical': 'Chlorantraniliprole (Borer). Avoid ratooning if Red Rot found.',
        'organic': 'Set treatment with Trichoderma, Light traps.'
    },
    'Millets': {
        'risk': 'Blast, Downy Mildew (Low risk generally).',
        'chemical': 'Metalaxyl (Downy Mildew).',
        'organic': 'Use resistant varieties, clean cultivation.'
    }
}

# --- MODEL TRAINING ---
@st.cache_resource
def train_model(df):
    # Features & Labels
    X = df.drop('label', axis=1)
    y = df['label']
    
    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Init Random Forest Classifier
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    # Compute accuracy
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    return rf, acc

# Load data and train model
df = generate_dataset()
model, accuracy = train_model(df)


# --- MAIN APP UI ---
st.title("🌱 AI-Based Crop Recommendation System")
st.markdown("Predict the **Best Suitable Crop**, check **Disease Risks**, and calculate **Estimated Profit** based on soil, weather, water parameters, and market insights.")

with st.sidebar:
    st.header("📋 Input Parameters")
    N = st.slider("Nitrogen (N)", 0, 150, 50)
    P = st.slider("Phosphorus (P)", 0, 150, 50)
    K = st.slider("Potassium (K)", 0, 150, 50)
    ph = st.slider("Soil pH", 0.0, 14.0, 6.5, step=0.1)
    temp = st.slider("Temperature (°C)", 0.0, 50.0, 25.0)
    humidity = st.slider("Humidity (%)", 0.0, 100.0, 60.0)
    rainfall = st.slider("Rainfall (mm)", 0.0, 400.0, 100.0)
    water = st.selectbox("Water Availability", ("Low", "Medium", "High"))
    
    # Basic validation check example
    if ph < 0 or ph > 14:
        st.error("Invalid pH value! Must be between 0 and 14.")
        
    predict_btn = st.button("Predict Best Crop", type="primary", use_container_width=True)
    
    st.markdown("---")
    st.markdown(f"**Model Accuracy:** `{accuracy * 100:.2f}%`")
    st.markdown("**Algorithm:** `Random Forest`")

if predict_btn:
    # 1. Prepare features 
    features = np.array([[N, P, K, temp, humidity, ph, rainfall]])
    
    # 2. Make prediction
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    
    st.markdown("---")
    st.header("🎯 Prediction Results")
    
    # Calculate profit for all crops to find the "maximum profit" crop
    all_profits = {}
    for crop in economics.keys():
        eco = economics[crop]
        base_yield = np.mean(eco['yield_range'])
        base_price = np.mean(eco['price_range'])
        cost = eco['cost']
        
        # Rule: Adjust yield based on water availability factor
        water_factor = 1.0
        if water == "Low":
            water_factor = 0.7 if crop not in ["Millets", "Groundnut"] else 0.95
        elif water == "High" and crop in ["Rice", "Sugarcane"]:
            water_factor = 1.1
        elif water == "High" and crop in ["Millets", "Groundnut"]:
            water_factor = 0.8
            
        final_yield = base_yield * water_factor
        # Formula: Profit = (Yield * Market Price) - Cost
        profit = (final_yield * base_price) - cost
        all_profits[crop] = profit
        
    best_profit_crop = max(all_profits, key=all_profits.get)
    max_profit_val = all_profits[best_profit_crop]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success(f"### 🌾 Recommended Crop: {prediction}")
        st.write(f"The AI model predicts **{prediction}** is biologically the most suitable crop for your land's specific conditions.")
        
    with col2:
        # Extra Feature: Highlight best crop based on MAXIMUM profit
        if prediction == best_profit_crop:
            st.info(f"### 💰 Most Profitable: {best_profit_crop}")
            st.write("Awesome! The recommended crop is also the **most profitable** choice out of all available options.")
        else:
            st.warning(f"### 💰 Highest Profit Alternative: {best_profit_crop}")
            st.write(f"While **{prediction}** is most suited, **{best_profit_crop}** could yield a higher overall maximum profit (Est. ₹{max_profit_val:,.2f}/Acre) if conditions can be controlled (e.g. via fertilizers or greenhouses).")

    # Economics block for the specifically RECOMMENDED CROP
    st.markdown("---")
    eco = economics[prediction]
    base_yield = np.mean(eco['yield_range'])
    base_price = np.mean(eco['price_range'])
    cost = eco['cost']
    water_factor = 1.0
    if water == "Low":
        water_factor = 0.7 if prediction not in ["Millets", "Groundnut"] else 0.95
    elif water == "High" and prediction in ["Rice", "Sugarcane"]:
        water_factor = 1.1
    elif water == "High" and prediction in ["Millets", "Groundnut"]:
        water_factor = 0.8
        
    final_yield = base_yield * water_factor
    profit = (final_yield * base_price) - cost

    st.subheader(f"📈 Yield, Cost, and Profit Analysis for {prediction}")
    
    met1, met2, met3, met4 = st.columns(4)
    met1.metric(label="Expected Yield", value=f"{final_yield:.2f} qt/acre")
    met2.metric(label="Cost of Cultivation", value=f"₹{cost:,.0f}/acre")
    met3.metric(label="Market Price", value=f"₹{base_price:,.0f}/qt")
    met4.metric(label="Estimated Profit", value=f"₹{profit:,.0f}/acre", delta=f"{profit/cost * 100:.1f}% ROI")

    st.write(f"**Suggested Target Markets:** {eco['markets']}")
    
    st.markdown("---")
    
    # Disease Risks block
    dis = disease_mapping[prediction]
    st.subheader(f"🦠 Disease Risks & Solutions for {prediction}")
    
    col_r1, col_r2, col_r3 = st.columns(3)
    with col_r1:
        st.error("**Disease Risks**")
        st.info(dis['risk'])
    with col_r2:
        st.warning("**Chemical Solutions**")
        st.info(dis['chemical'])
    with col_r3:
        st.success("**Organic Solutions**")
        st.info(dis['organic'])

    st.markdown("---")
    st.subheader("📝 Input Conditions Summary")
    
    # Create an inline table for input conditions summary visualization
    st.table(pd.DataFrame({
        "Nitrogen (N)": [N], "Phosphorus (P)": [P], "Potassium (K)": [K], 
        "Soil pH": [ph], "Temp (°C)": [temp], "Humidity (%)": [humidity], 
        "Rainfall (mm)": [rainfall], "Water Availability": [water]
    }, index=["Your Input Values"]))
