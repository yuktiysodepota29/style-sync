import streamlit as st
import sqlite3
import pandas as pd
import pickle
import tensorflow
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from sklearn.neighbors import NearestNeighbors
import numpy as np
from numpy.linalg import norm
import cv2
import os
from PIL import Image
import tempfile
import time

# --- 1. DATABASE BACKEND (SQLite) ---
DB_FILE = "stylesync.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users(username TEXT PRIMARY KEY,password TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS cart
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT,product_name TEXT,price
                  REAL,size TEXT,image_path TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS orders 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  username TEXT, product_name TEXT, price REAL, size TEXT, image_path TEXT, date TEXT)''')
    conn.commit()
    conn.close()

def db_register_user(username, password):
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("INSERT INTO users VALUES (?, ?)", (username, password))
        conn.commit()
        conn.close()
        return True
    except: return False

def db_login_user(username, password):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
    user = c.fetchone()
    conn.close()
    return user

def db_add_to_cart(username, prod_name, price, size, img_path):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("INSERT INTO cart (username, product_name, price, size, image_path) VALUES (?, ?, ?, ?, ?)",
              (username, prod_name, price, size, img_path))
    conn.commit()
    conn.close()

def db_get_data(table, username):
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql(f"SELECT * FROM {table} WHERE username='{username}'", conn)
    conn.close()
    return df.to_dict('records')

def db_remove_from_cart(item_id):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM cart WHERE id=?", (item_id,))
    conn.commit()
    conn.close()

def db_place_order(username):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    order_time = time.strftime('%Y-%m-%d %H:%M')
    # Move items from Cart to Orders table
    c.execute(f"INSERT INTO orders (username, product_name, price, size, image_path, date) "
              f"SELECT username, product_name, price, size, image_path, '{order_time}' "
              f"FROM cart WHERE username=?", (username,))
    c.execute("DELETE FROM cart WHERE username=?", (username,))
    conn.commit()
    conn.close()

init_db()

# --- 2. ML LOGIC (Pattern + Color) ---
@st.cache_resource
def load_model():
    model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    model.trainable = False
    return tensorflow.keras.Sequential([model, GlobalMaxPooling2D()])

@st.cache_data
def load_features():
    try:
        feature_list = pickle.load(open('embeddings.pkl', 'rb'))
        filenames = pickle.load(open('filenames.pkl', 'rb'))
        return feature_list, filenames
    except: return None, None

def extract_hsv_histogram(img_path):
    img = cv2.imread(img_path)
    if img is None: return None
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([img_hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

def extract_features(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    expanded_img = np.expand_dims(img_array, axis=0)
    processed_img = preprocess_input(expanded_img)
    pattern_feats = model.predict(processed_img, verbose=0).flatten()
    pattern_feats /= (norm(pattern_feats) + 1e-8)
    color_feats = extract_hsv_histogram(img_path)
    color_feats /= (norm(color_feats) + 1e-8)
    combined = np.concatenate([pattern_feats * 0.6, color_feats * 0.4])
    return combined / (norm(combined) + 1e-8)

# --- 3. UI CONFIG & THEME ---
st.set_page_config(page_title="StyleSync", page_icon="👗", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background-color: #8D94BA; }
section[data-testid="stSidebar"] { background-color: #ADB9E3; }
.stButton>button { background: #2D3142 !important; color: white !important; border-radius: 12px; }
.auth-box { background: rgba(255,255,255,0.2); padding: 30px; border-radius: 20px; backdrop-filter: blur(10px); }
</style>
""", unsafe_allow_html=True)

if 'logged_in' not in st.session_state: st.session_state.logged_in = False
if 'user' not in st.session_state: st.session_state.user = None
if 'page' not in st.session_state: st.session_state.page = 'home'
if 'selected_product' not in st.session_state: st.session_state.selected_product = None
if 'recommendations' not in st.session_state: st.session_state.recommendations = []

# --- 4. AUTH PAGE ---
if not st.session_state.logged_in:
    _, col, _ = st.columns([1, 1.5, 1])
    with col:
        st.markdown('<div class="auth-box">', unsafe_allow_html=True)
        st.title("💜 StyleSync")
        t1, t2 = st.tabs(["Login", "Sign Up"])
        with t1:
            u, p = st.text_input("User"), st.text_input("Pass", type="password")
            if st.button("Enter", use_container_width=True):
                if db_login_user(u, p):
                    st.session_state.logged_in, st.session_state.user = True, u
                    st.rerun()
        with t2:
            nu, npw = st.text_input("New User"), st.text_input("New Pass", type="password")
            if st.button("Sign Up", use_container_width=True):
                if db_register_user(nu, npw): st.success("Account Created!")
        st.markdown('</div>', unsafe_allow_html=True)
    st.stop()

# --- 5. NAVIGATION ---
user_cart = db_get_data('cart', st.session_state.user)

with st.sidebar:
    st.title(f"Hi, {st.session_state.user}! ✨")
    if st.button("🏠 Home", use_container_width=True): st.session_state.page='home'; st.rerun()
    if st.button(f"🛒 Cart ({len(user_cart)})", use_container_width=True): st.session_state.page='cart'; st.rerun()
    if st.button("📜 Order History", use_container_width=True): st.session_state.page='history'; st.rerun()
    st.markdown("---")
    if st.button("🚪 Logout", use_container_width=True): st.session_state.logged_in=False; st.rerun()

# --- 6. PAGES ---

# --- HOME ---
if st.session_state.page == 'home':
    st.title("👗 Explore Your Style")
    up_file = st.file_uploader("Upload clothing", type=['jpg','png','jpeg'])
    if up_file:
        img = Image.open(up_file)
        st.image(img, width=200)
        if st.button("🔍 Find Similar"):
            m, (f, files) = load_model(), load_features()
            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
                img.convert('RGB').save(tmp.name)
                q_feat = extract_features(tmp.name, m)
                neighbors = NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean').fit(f)
                indices = neighbors.kneighbors([q_feat])[1][0]
                st.session_state.recommendations = [files[i] for i in indices]
                st.rerun()

    if st.session_state.recommendations:
        cols = st.columns(3)
        for i, path in enumerate(st.session_state.recommendations):
            with cols[i%3]:
                p = path.replace("\\", "/")
                st.image(p, use_container_width=True)
                if st.button("View Details", key=f"v_{i}"):
                    st.session_state.selected_product = {"name": "Fashion Item", "price": np.random.randint(1500, 5000), "image": p}
                    st.session_state.page = 'details'
                    st.rerun()

# --- DETAILS ---
elif st.session_state.page == 'details':
    prod = st.session_state.selected_product
    c1, c2 = st.columns(2)
    with c1: st.image(prod['image'], use_container_width=True)
    with c2:
        st.title(prod['name'])
        st.header(f"₹{prod['price']}")
        st.markdown("#### 📏 Size Chart")
        st.table(pd.DataFrame({'Size': ['S','M','L','XL'], 'Chest': [36,38,40,42]}))
        sz = st.selectbox("Size", ['S','M','L','XL'])
        if st.button("🛒 Add to Cart", type="primary"):
            db_add_to_cart(st.session_state.user, prod['name'], prod['price'], sz, prod['image'])
            st.success("Added!")

# --- CART ---
elif st.session_state.page == 'cart':
    st.title("🛒 Your Cart")
    if not user_cart: st.info("Cart is empty!")
    else:
        total = 0
        for item in user_cart:
            c1, c2, c3 = st.columns([1, 2, 1])
            with c1: st.image(item['image_path'], width=150)
            with c2:
                st.markdown(f"### {item['product_name']}")
                st.write(f"Size: {item['size']} | Price: ₹{item['price']}")
                total += item['price']
            with c3:
                if st.button("🗑️ Remove", key=f"del_{item['id']}"):
                    db_remove_from_cart(item['id'])
                    st.rerun()
            st.divider()
        st.subheader(f"Total: ₹{total}")
        if st.button("📦 Proceed to Checkout"): st.session_state.page='checkout'; st.rerun()

# --- CHECKOUT ---
elif st.session_state.page == 'checkout':
    st.title("📦 Checkout (COD)")
    total = sum(i['price'] for i in user_cart)
    col_a, col_b = st.columns([2, 1])
    with col_b:
        st.markdown("### Order Summary")
        for i in user_cart:
            st.image(i['image_path'], width=80)
            st.caption(f"{i['product_name']} - ₹{i['price']}")
        st.subheader(f"Total: ₹{total}")
    with col_a:
        with st.form("cod_form"):
            st.text_input("Name*")
            st.text_area("Address*")
            if st.form_submit_button("✅ Place Order"):
                db_place_order(st.session_state.user)
                st.balloons()
                st.success("Order Placed! Returning Home in 3 seconds...")
                # Automatic Redirect Logic
                st.markdown("""<script>setTimeout(function(){ window.location.reload(); }, 3000);</script>""", unsafe_allow_html=True)
                st.session_state.page = 'home'
                time.sleep(3)
                st.rerun()

# --- HISTORY ---
elif st.session_state.page == 'history':
    st.title("📜 Order History")
    hist = db_get_data('orders', st.session_state.user)
    if not hist: st.warning("No orders found.")
    else:
        for order in hist[::-1]:
            with st.container():
                c1, c2 = st.columns([1, 5])
                c1.image(order['image_path'], width=100)
                c2.write(f"**{order['product_name']}** (Size: {order['size']})")
                c2.write(f"Price: ₹{order['price']} | Date: {order['date']}")
                st.divider()