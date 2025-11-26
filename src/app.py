import pandas as pd
import numpy as np
import pickle
import json
import os
from flask import Flask, request, jsonify
from flask_cors import CORS

# --- CONFIGURACIÓN DE LA APP ---
app = Flask(__name__)
# Habilitar CORS para que tu Frontend (Vercel/Netlify) pueda hablar con este Backend (Render)
CORS(app) 

# --- RUTAS DE ARCHIVOS (Corregido para estructura src/) ---
# 1. Obtenemos la ruta de 'src'
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 2. Subimos un nivel para llegar a la raíz del proyecto
BASE_DIR = os.path.dirname(CURRENT_DIR)

# Ahora las rutas buscarán en la raíz del proyecto, no dentro de src
MODEL_PATH = os.path.join(BASE_DIR, "models", "Private_score.sav")
STORE_PATH = os.path.join(BASE_DIR, "data", "store_enriched.csv")
TEST_PATH = os.path.join(BASE_DIR, "data", "test.csv")
DASHBOARD_JSON_PATH = os.path.join(BASE_DIR, "data", "dashboard_data.json")

# --- VARIABLES GLOBALES (CACHE EN MEMORIA RAM) ---
model = None
store_df = None
test_df = None
dashboard_data = None 

# --- DEFINICIÓN DE MÉTRICAS (Necesario para cargar el Pickle) ---
# Estas funciones deben existir antes de cargar el modelo porque pickle guarda la referencia
import sys

# 1. Asegúrate de que las funciones estén definidas (Ya las tienes, pero verifícalo)
def rmspe(y, y_hat):
    y = np.array(y)
    y_hat = np.array(y_hat)
    mask = (y != 0)
    if len(y[mask]) == 0: return 0.0 
    return np.sqrt(np.mean(((y[mask] - y_hat[mask]) / y[mask]) ** 2))

def rmspe_xg(yhat, y):
    y_true = np.expm1(y.get_label())
    y_pred = np.expm1(yhat)
    return 'rmspe', rmspe(y_true, y_pred) 

# 2. EL TRUCO DE MAGIA (Monkey Patching) 🪄
# Esto inyecta tus funciones dentro del módulo __main__ del sistema
# para que pickle las encuentre donde espera.
import __main__
setattr(__main__, "rmspe", rmspe)
setattr(__main__, "rmspe_xg", rmspe_xg)

# --- CARGA DE RECURSOS AL INICIAR SERVIDOR ---
print("--- INICIANDO SERVIDOR DE PRODUCCIÓN ---")

# 1. Cargar Modelo
try:
    model = pickle.load(open(MODEL_PATH, "rb"))
    print(f"✅ Modelo cargado: {MODEL_PATH}")
except Exception as e:
    print(f"❌ Error cargando modelo: {e}")

# 2. Cargar Info de Tiendas (Ligero)
try:
    store_df = pd.read_csv(STORE_PATH)
    store_df['Store'] = pd.to_numeric(store_df['Store'], errors='coerce')
    print(f"✅ Datos de tiendas cargados: {STORE_PATH}")
except Exception as e:
    print(f"❌ Error cargando store_enriched.csv: {e}")

# 3. Cargar Info de Calendario/Test (Ligero)
try:
    test_df = pd.read_csv(TEST_PATH)
    test_df['Date'] = pd.to_datetime(test_df['Date'])
    test_df['Store'] = pd.to_numeric(test_df['Store'], errors='coerce')
    test_df['Open'] = test_df['Open'].fillna(1)
    print(f"✅ Datos de test (calendario) cargados: {TEST_PATH}")
except Exception as e:
    print(f"❌ Error cargando test.csv: {e}")

# 4. CARGAR DASHBOARD PRE-CALCULADO (JSON)
# Esto es lo que hace que tu servidor sea rápido y barato
try:
    if os.path.exists(DASHBOARD_JSON_PATH):
        with open(DASHBOARD_JSON_PATH, 'r') as f:
            dashboard_data = json.load(f)
        print(f"✅ Dashboard Data (JSON) cargado correctamente.")
    else:
        print(f"⚠️ AVISO: No se encontró {DASHBOARD_JSON_PATH}. El dashboard estará vacío.")
except Exception as e:
    print(f"❌ Error cargando JSON del dashboard: {e}")


# ==========================================
#      SECCIÓN 1: ENDPOINTS DASHBOARD
# ==========================================

@app.route("/dashboard/kpis", methods=["GET"])
def get_dashboard_kpis():
    # Si no hay datos cargados, devolver error o vacíos
    if not dashboard_data: 
        return jsonify({"error": "Dashboard data not available"}), 500
    
    kpis = dashboard_data.get("kpis", {})
    
    # Obtenemos el total de tiendas del CSV store_enriched si es posible
    total_stores_real = len(store_df) if store_df is not None else 0

    return jsonify({
        "total_stores": total_stores_real,
        "total_records": kpis.get("total_records", 0),
        "total_sales": kpis.get("total_sales", 0),
        "total_customers": kpis.get("total_customers", 0),
        "data_quality": "100%" 
    })

@app.route("/dashboard/sales-history", methods=["GET"])
def get_sales_history():
    if not dashboard_data: return jsonify([])
    # El JSON ya tiene la estructura lista para el frontend
    # Mapeamos las claves para asegurar compatibilidad
    raw_data = dashboard_data.get("monthly_sales", [])
    result = [{"mes": r["Date"], "ventas": r["Sales"], "clientes": r["Customers"]} for r in raw_data]
    return jsonify(result)

@app.route("/dashboard/quarterly", methods=["GET"])
def get_quarterly_data():
    if not dashboard_data: return jsonify([])
    raw_data = dashboard_data.get("quarterly_sales", [])
    result = [{"trimestre": r["Quarter"], "ventas": r["Sales"]} for r in raw_data]
    return jsonify(result)

@app.route("/dashboard/top-stores", methods=["GET"])
def get_top_stores():
    if not dashboard_data: return jsonify([])
    return jsonify(dashboard_data.get("top_stores_real", []))

@app.route("/dashboard/store-types", methods=["GET"])
def get_store_types():
    # Usamos store_df porque es estático y ligero
    if store_df is None: return jsonify([])
    
    counts = store_df['StoreType'].value_counts()
    colors = {'a': "hsl(var(--primary))", 'b': "hsl(var(--accent))", 'c': "hsl(var(--gold))", 'd': "hsl(var(--muted))"}
    
    result = []
    for stype, count in counts.items():
        result.append({
            "name": f"Tipo {stype.upper()}", 
            "value": int(count), 
            "color": colors.get(stype, "#888")
        })
    return jsonify(result)


# ==========================================
#      SECCIÓN 2: LÓGICA DE PREDICCIÓN
# ==========================================

# Mapeos necesarios para el modelo
state_holiday_map = {'0': 0, 'a': 1, 'b': 2, 'c': 3, 0: 0}
store_type_map = {'a': 0, 'b': 1, 'c': 2, 'd': 3}
assortment_map = {'a': 0, 'b': 1, 'c': 2} 
MODEL_FEATURES = [
    'Store', 'CompetitionDistance', 'Promo', 'Promo2', 'StateHoliday',
    'StoreType', 'Assortment', 'AvgSales', 'MedSales', 'DayOfWeek',
    'Week', 'Day', 'Month', 'Year', 'CompetitionOpenSinceMonth',
    'CompetitionOpenSinceYear', 'Promo2SinceWeek', 'Promo2SinceYear'
]

def create_features(input_row, store_info):
    """Genera el DataFrame con las features exactas que espera el modelo"""
    df = pd.DataFrame([input_row])
    
    # Procesamiento de Fechas
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['DayOfWeek'] = df['Date'].dt.dayofweek + 1
    df['Week'] = df['Date'].dt.isocalendar().week.astype(int)
    
    if 'StateHoliday' not in df.columns: df['StateHoliday'] = 0
    df['StateHoliday'] = df['StateHoliday'].astype(str).map(state_holiday_map).fillna(0).astype(int)
    
    # Merge con info de tienda
    df['Store'] = df['Store'].astype(int)
    merged = pd.merge(df, store_info, on='Store', how='left')
    
    # Mapeos
    merged['StoreType'] = merged['StoreType'].map(store_type_map).fillna(0).astype(int)
    merged['Assortment'] = merged['Assortment'].map(assortment_map).fillna(0).astype(int)
    
    # Cálculos de tiempos (Competencia y Promo2)
    for col in ['CompetitionOpenSinceYear', 'CompetitionOpenSinceMonth', 'Promo2SinceYear', 'Promo2SinceWeek']:
        if col in merged.columns: merged[col] = merged[col].fillna(0)
            
    merged['MonthsCompetitionOpen'] = 12 * (merged['Year'] - merged['CompetitionOpenSinceYear']) + \
                                      (merged['Month'] - merged['CompetitionOpenSinceMonth'])
    
    merged['WeeksPromoOpen'] = 12 * (merged['Year'] - merged['Promo2SinceYear']) + \
                               (merged['Week'] - merged['Promo2SinceWeek'])

    merged['MonthsCompetitionOpen'] = merged['MonthsCompetitionOpen'].apply(lambda x: x if x > 0 else 0)
    merged['WeeksPromoOpen'] = merged['WeeksPromoOpen'].apply(lambda x: x if x > 0 else 0)
    
    merged['CompetitionDistance'] = np.log1p(merged['CompetitionDistance'].fillna(0))
    
    merged = merged.fillna(0)
    
    # Ordenar columnas
    for col in MODEL_FEATURES:
        if col not in merged.columns: merged[col] = 0
            
    return merged[MODEL_FEATURES]

@app.route("/stores", methods=["GET"])
def get_stores():
    if store_df is None: return jsonify({"error": "No data"}), 500
    try:
        stores_list = store_df[['Store', 'StoreType']].drop_duplicates().sort_values('Store')
        result = [{"id": str(r['Store']), "name": f"Tienda {r['Store']} (Tipo {r['StoreType']})"} for _, r in stores_list.iterrows()]
        return jsonify(result)
    except Exception as e: return jsonify({"error": str(e)}), 500

@app.route("/predict", methods=["POST"])
def predict():
    if model is None: return jsonify({"error": "Modelo no cargado"}), 500
    try:
        data = request.json
        store_id = int(data.get('Store'))
        date_str = data.get('Date')
        input_date = pd.to_datetime(date_str)
        
        # Buscar en Calendario Real (test.csv)
        match = pd.DataFrame()
        if test_df is not None:
            match = test_df[(test_df['Store'] == store_id) & (test_df['Date'] == input_date)]
        
        if not match.empty:
            row_test = match.iloc[0]
            promo = row_test['Promo']
            state_holiday = row_test['StateHoliday']
            is_open = int(row_test['Open'])
            source = "test_csv"
        else:
            # Fallback si la fecha no está en test.csv
            promo = 0
            state_holiday = "0"
            is_open = 1
            source = "default"

        if is_open == 0:
            return jsonify({
                'store_id': store_id,
                'date': date_str,
                'predicted_sales': 0.0,
                'status': 'Closed',
                'source': source
            })

        # Preparar datos para modelo
        input_data = {
            'Store': store_id,
            'Date': date_str,
            'Promo': promo,
            'StateHoliday': state_holiday,
            'Open': is_open
        }
        
        features_df = create_features(input_data, store_df)
        log_prediction = model.predict(features_df)
        prediction = float(np.expm1(log_prediction)[0]) # Convertir a float nativo de Python
        
        return jsonify({
            'store_id': store_id,
            'date': date_str,
            'predicted_sales': max(0.0, round(prediction, 2)),
            'promo_active': int(promo),
            'status': 'Open'
        })

    except Exception as e:
        print(f"ERROR en predict: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # En local se usa debug=True. En Render, Gunicorn ignora esto.
    app.run(host='0.0.0.0', port=5000, debug=True)