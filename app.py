import pandas as pd
import numpy as np
import pickle
import json  # <--- Importante
import os
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
# Permitir CORS desde cualquier lugar (para evitar bloqueos entre Render y Vercel)
CORS(app, resources={r"/*": {"origins": "*"}})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "Private_score.sav")
STORE_PATH = os.path.join(BASE_DIR, "data", "store_enriched.csv")
TEST_PATH = os.path.join(BASE_DIR, "data", "test.csv")
# AHORA USAMOS EL JSON, NO EL CSV GIGANTE
DASHBOARD_JSON_PATH = os.path.join(BASE_DIR, "data", "dashboard_data.json")

# ... (Tus funciones rmspe y rmspe_xg siguen igual) ...

# --- VARIABLES GLOBALES ---
model = None
store_df = None
test_df = None
dashboard_data = None # Cache del json

# --- CARGA DE DATOS ---
# Cargar Modelo, Store y Test igual que antes...
try:
    model = pickle.load(open(MODEL_PATH, "rb"))
except: print("Error Modelo")

try:
    store_df = pd.read_csv(STORE_PATH)
    store_df['Store'] = pd.to_numeric(store_df['Store'], errors='coerce')
except: print("Error Store CSV")

try:
    test_df = pd.read_csv(TEST_PATH)
    test_df['Date'] = pd.to_datetime(test_df['Date'])
    test_df['Store'] = pd.to_numeric(test_df['Store'], errors='coerce')
    test_df['Open'] = test_df['Open'].fillna(1)
except: print("Error Test CSV")

# CARGAR EL JSON OPTIMIZADO
try:
    with open(DASHBOARD_JSON_PATH, 'r') as f:
        dashboard_data = json.load(f)
    print("✅ Dashboard JSON cargado correctamente.")
except Exception as e:
    print(f"❌ Error cargando JSON: {e}")


# --- ENDPOINTS OPTIMIZADOS ---

@app.route("/dashboard/kpis", methods=["GET"])
def get_dashboard_kpis():
    if not dashboard_data: return jsonify({"error": "No data"}), 500
    
    kpis = dashboard_data["kpis"]
    total_stores = len(store_df) if store_df is not None else 0
    
    return jsonify({
        "total_stores": total_stores,
        "total_records": kpis["total_records"],
        "total_sales": kpis["total_sales"],
        "total_customers": kpis["total_customers"],
        "data_quality": "100%"
    })

@app.route("/dashboard/sales-history", methods=["GET"])
def get_sales_history():
    if not dashboard_data: return jsonify([])
    # El JSON ya tiene el formato correcto, solo mapeamos claves si es necesario
    raw = dashboard_data["monthly_sales"]
    result = [{"mes": r["Date"], "ventas": r["Sales"], "clientes": r["Customers"]} for r in raw]
    return jsonify(result)

@app.route("/dashboard/quarterly", methods=["GET"])
def get_quarterly_data():
    if not dashboard_data: return jsonify([])
    raw = dashboard_data["quarterly_sales"]
    result = [{"trimestre": r["Quarter"], "ventas": r["Sales"]} for r in raw]
    return jsonify(result)

@app.route("/dashboard/top-stores", methods=["GET"])
def get_top_stores():
    if not dashboard_data: return jsonify([])
    return jsonify(dashboard_data["top_stores_real"])

@app.route("/dashboard/store-types", methods=["GET"])
def get_store_types():
    # Este sigue usando store_df (es ligero)
    if store_df is None: return jsonify([])
    counts = store_df['StoreType'].value_counts()
    colors = {'a': "hsl(var(--primary))", 'b': "hsl(var(--accent))", 'c': "hsl(var(--gold))", 'd': "hsl(var(--muted))"}
    result = []
    for stype, count in counts.items():
        result.append({"name": f"Tipo {stype.upper()}", "value": int(count), "color": colors.get(stype, "#888")})
    return jsonify(result)

# ... (MANTÉN TUS ENDPOINTS /predict y /stores IGUAL QUE ANTES) ...

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)