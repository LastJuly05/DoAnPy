"""
app.py - Hệ thống quản lý bán hàng desktop (Tkinter) + REST API (Flask) + YOLO scan

Lưu ý:
- Cài dependencies: flask pillow opencv-python ultralytics torch torchvision
- Chạy: python app.py
"""
import os
import threading
import time
import sqlite3
import json
from datetime import datetime
from pathlib import Path
from queue import Queue

# GUI
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

# CV / YOLO
import cv2
import numpy as np

# Try import ultralytics YOLO first, fallback to torch.hub yolov5
YOLO_AVAILABLE = False
use_ultralytics = False
yolo_model = None
try:
    from ultralytics import YOLO
    use_ultralytics = True
    YOLO_AVAILABLE = True
except Exception:
    try:
        import torch
        YOLO_AVAILABLE = True
    except Exception:
        YOLO_AVAILABLE = False

# REST API
from flask import Flask, request, jsonify

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "pos.db"

# --------------------------
# Data layer: Product, Inventory (SQLite)
# --------------------------
class Product:
    def __init__(self, sku: str, name: str, price: float, barcode: str=None):
        self.sku = sku
        self.name = name
        self.price = float(price)
        self.barcode = barcode or ""

class Inventory:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self._ensure_db()

    def _connect(self):
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    def _ensure_db(self):
        con = self._connect()
        cur = con.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS products (
                sku TEXT PRIMARY KEY,
                name TEXT,
                price REAL,
                barcode TEXT
            );
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS sales (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                items_json TEXT,
                total REAL
            );
        """)
        con.commit()
        con.close()

    def add_product(self, product: Product):
        con = self._connect()
        cur = con.cursor()
        cur.execute("INSERT OR REPLACE INTO products (sku,name,price,barcode) VALUES (?,?,?,?)",
                    (product.sku, product.name, product.price, product.barcode))
        con.commit()
        con.close()

    def delete_product(self, sku):
        con = self._connect()
        cur = con.cursor()
        cur.execute("DELETE FROM products WHERE sku = ?", (sku,))
        con.commit()
        con.close()

    def list_products(self):
        con = self._connect()
        cur = con.cursor()
        cur.execute("SELECT sku,name,price,barcode FROM products")
        rows = cur.fetchall()
        con.close()
        return [Product(*r) for r in rows]

    def find_by_sku(self, sku):
        con = self._connect()
        cur = con.cursor()
        cur.execute("SELECT sku,name,price,barcode FROM products WHERE sku=?", (sku,))
        r = cur.fetchone()
        con.close()
        return Product(*r) if r else None

    def find_by_name(self, name):
        # simple substring match
        con = self._connect()
        cur = con.cursor()
        cur.execute("SELECT sku,name,price,barcode FROM products WHERE name LIKE ?", (f"%{name}%",))
        rows = cur.fetchall()
        con.close()
        return [Product(*r) for r in rows]

    def save_sale(self, items, total):
        con = self._connect()
        cur = con.cursor()
        ts = datetime.now().isoformat()
        items_json = json.dumps([{"sku":it["sku"], "name":it["name"], "price":it["price"], "qty":it["qty"]} for it in items])
        cur.execute("INSERT INTO sales (timestamp, items_json, total) VALUES (?,?,?)", (ts, items_json, total))
        con.commit()
        con.close()
        return cur.lastrowid

inventory = Inventory()

# --------------------------
# Simple YOLO wrapper
# --------------------------
def init_yolo():
    global yolo_model, YOLO_AVAILABLE, use_ultralytics
    if not YOLO_AVAILABLE:
        print("YOLO không có sẵn. Cài torch / ultralytics để bật tính năng quét.")
        return None
    try:
        if use_ultralytics:
            print("Tải ultralytics YOLO model (yolov8n hoặc yolov5s fallback)...")
            try:
                yolo_model = YOLO("yolov8n.pt")  # nếu bạn fine-tune model, đặt path ở đây
            except Exception:
                # fallback to yolov5s via ultralytics wrapper
                yolo_model = YOLO("yolov5s.pt")
        else:
            # fallback: torch.hub yolov5
            print("Tải YOLOv5 (torch.hub)...")
            import torch
            yolo_model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
        print("YOLO model sẵn sàng")
    except Exception as e:
        print("Khởi tạo YOLO thất bại:", e)
        yolo_model = None

def detect_objects_image(image_path):
    """
    Trả về danh sách detections: [{'label':str, 'conf':float, 'box':[x1,y1,x2,y2]}, ...]
    """
    global yolo_model
    if yolo_model is None:
        return []

    results = []
    try:
        if use_ultralytics and hasattr(yolo_model, 'predict') or hasattr(yolo_model, '__call__'):
            # ultralytics API
            res = yolo_model.predict(source=str(image_path), imgsz=640, save=False, conf=0.3, verbose=False)
            # res có thể là list per image
            # iterate results[0].boxes
            r0 = res[0]
            boxes = getattr(r0, 'boxes', None)
            if boxes is not None:
                for b in boxes:
                    cls = int(b.cls[0]) if hasattr(b, 'cls') else int(b.cls)
                    conf = float(b.conf[0]) if hasattr(b, 'conf') else float(b.conf)
                    label = yolo_model.names[cls] if hasattr(yolo_model, 'names') else str(cls)
                    xyxy = b.xyxy[0].tolist() if hasattr(b, 'xyxy') else []
                    results.append({'label': label, 'conf': conf, 'box': xyxy})
        else:
            # yolov5 via torch.hub
            res = yolo_model(str(image_path))
            ps = res.pandas().xyxy[0]
            for _, row in ps.iterrows():
                results.append({'label': row['name'], 'conf': float(row['confidence']), 'box': [row['xmin'], row['ymin'], row['xmax'], row['ymax']]})
    except Exception as e:
        print("Lỗi khi detect:", e)
    return results

# simple fuzzy match: try exact, then substring
def map_detections_to_products(detections):
    """
    detections: list of {'label','conf'}
    return list of Product suggestions (with score)
    """
    suggestions = []
    for d in detections:
        label = d['label']
        conf = d['conf']
        # try exact name match
        prods = inventory.find_by_name(label)
        if prods:
            for p in prods:
                suggestions.append((p, conf))
        else:
            # try split words
            words = label.replace('_',' ').split()
            matched = set()
            for w in words:
                if len(w) < 3: continue
                found = inventory.find_by_name(w)
                for f in found:
                    if f.sku not in matched:
                        suggestions.append((f, conf * 0.8))
                        matched.add(f.sku)
    # sort by confidence
    suggestions.sort(key=lambda x: x[1], reverse=True)
    # return unique by sku keeping highest score
    seen = {}
    out = []
    for p,score in suggestions:
        if p.sku not in seen:
            seen[p.sku] = score
            out.append({'product': p, 'score': score})
    return out

# --------------------------
# Cart / POS logic
# --------------------------
class Cart:
    def __init__(self):
        self.items = []  # each item: {'sku','name','price','qty'}

    def add(self, product: Product, qty=1):
        for it in self.items:
            if it['sku'] == product.sku:
                it['qty'] += qty
                return
        self.items.append({'sku': product.sku, 'name': product.name, 'price': product.price, 'qty': qty})

    def remove(self, sku):
        self.items = [it for it in self.items if it['sku'] != sku]

    def total(self):
        return sum(it['price']*it['qty'] for it in self.items)

    def clear(self):
        self.items = []

# --------------------------
# Flask API (run in thread)
# --------------------------
api_app = Flask("pos_api")

@api_app.route('/products', methods=['GET'])
def api_products():
    prods = inventory.list_products()
    return jsonify([{'sku':p.sku,'name':p.name,'price':p.price,'barcode':p.barcode} for p in prods])

@api_app.route('/products', methods=['POST'])
def api_add_product():
    data = request.json
    if not data or 'sku' not in data:
        return jsonify({'error':'sku required'}), 400
    p = Product(data['sku'], data.get('name',''), data.get('price',0.0), data.get('barcode',''))
    inventory.add_product(p)
    return jsonify({'ok':True})

@api_app.route('/sales', methods=['POST'])
def api_save_sale():
    data = request.json
    items = data.get('items',[])
    total = data.get('total',0.0)
    sale_id = inventory.save_sale(items, total)
    return jsonify({'ok':True,'sale_id':sale_id})

def run_api():
    api_app.run(port=5001, debug=False, use_reloader=False)

# --------------------------
# GUI (Tkinter)
# --------------------------
class POSApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("POS Desktop - Simple")
        self.geometry("1000x650")
        self.cart = Cart()
        self.detect_queue = Queue()
        self._build_ui()
        # start API thread
        threading.Thread(target=run_api, daemon=True).start()
        # init yolo in background
        threading.Thread(target=init_yolo, daemon=True).start()

    def _build_ui(self):
        nb = ttk.Notebook(self)
        nb.pack(fill='both', expand=True)

        # Inventory tab
        self.tab_inventory = ttk.Frame(nb)
        nb.add(self.tab_inventory, text="Inventory")
        self._build_inventory_tab(self.tab_inventory)

        # Scanner tab
        self.tab_scanner = ttk.Frame(nb)
        nb.add(self.tab_scanner, text="Scanner (YOLO)")
        self._build_scanner_tab(self.tab_scanner)

        # POS tab
        self.tab_pos = ttk.Frame(nb)
        nb.add(self.tab_pos, text="POS / Checkout")
        self._build_pos_tab(self.tab_pos)

    def _build_inventory_tab(self, frame):
        left = ttk.Frame(frame)
        left.pack(side='left', fill='y', padx=8, pady=8)
        ttk.Label(left, text="Add / Edit Product").pack(anchor='w')
        self.ent_sku = ttk.Entry(left); ttk.Label(left, text="SKU").pack(anchor='w'); self.ent_sku.pack(fill='x')
        self.ent_name = ttk.Entry(left); ttk.Label(left, text="Name").pack(anchor='w'); self.ent_name.pack(fill='x')
        self.ent_price = ttk.Entry(left); ttk.Label(left, text="Price").pack(anchor='w'); self.ent_price.pack(fill='x')
        self.ent_barcode = ttk.Entry(left); ttk.Label(left, text="Barcode").pack(anchor='w'); self.ent_barcode.pack(fill='x')
        ttk.Button(left, text="Add / Update", command=self.add_product_from_form).pack(fill='x', pady=4)
        ttk.Button(left, text="Delete by SKU", command=self.delete_product_from_form).pack(fill='x', pady=4)
        ttk.Button(left, text="Refresh List", command=self.refresh_products).pack(fill='x', pady=4)

        right = ttk.Frame(frame)
        right.pack(side='left', fill='both', expand=True, padx=8, pady=8)
        self.tree_products = ttk.Treeview(right, columns=('sku','name','price','barcode'), show='headings')
        for c in ('sku','name','price','barcode'):
            self.tree_products.heading(c, text=c)
            self.tree_products.column(c, width=120)
        self.tree_products.pack(fill='both', expand=True)
        self.refresh_products()

    def add_product_from_form(self):
        sku = self.ent_sku.get().strip()
        name = self.ent_name.get().strip()
        price = self.ent_price.get().strip()
        barcode = self.ent_barcode.get().strip()
        if not sku or not name or not price:
            messagebox.showerror("Lỗi", "Nhập SKU, name và price.")
            return
        try:
            p = Product(sku, name, float(price), barcode)
            inventory.add_product(p)
            messagebox.showinfo("OK","Đã lưu sản phẩm")
            self.refresh_products()
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    def delete_product_from_form(self):
        sku = self.ent_sku.get().strip()
        if not sku:
            messagebox.showerror("Lỗi","Nhập SKU để xoá")
            return
        inventory.delete_product(sku)
        self.refresh_products()

    def refresh_products(self):
        for r in self.tree_products.get_children():
            self.tree_products.delete(r)
        for p in inventory.list_products():
            self.tree_products.insert('', 'end', values=(p.sku,p.name,p.price,p.barcode))

    def _build_scanner_tab(self, frame):
        top = ttk.Frame(frame)
        top.pack(fill='x', padx=8, pady=8)
        ttk.Button(top, text="Load image and Detect", command=self.select_image_and_detect).pack(side='left', padx=4)
        ttk.Button(top, text="Use Webcam (detect)", command=self.detect_from_webcam).pack(side='left', padx=4)
        self.lbl_detect_status = ttk.Label(top, text="YOLO status: Initializing...")
        self.lbl_detect_status.pack(side='left', padx=12)
        # results list
        self.frame_results = ttk.Frame(frame)
        self.frame_results.pack(fill='both', expand=True, padx=8, pady=8)
        self.lv_results = ttk.Treeview(self.frame_results, columns=('name','score'), show='headings')
        self.lv_results.heading('name', text='Product')
        self.lv_results.heading('score', text='Score')
        self.lv_results.pack(fill='both', expand=True)

        ttk.Button(frame, text="Add selected to cart", command=self.add_selected_detection_to_cart).pack(pady=4)

        # update YOLO status periodically
        self.after(1000, self._update_yolo_status)

    def _update_yolo_status(self):
        self.lbl_detect_status.config(text=f"YOLO status: {'Ready' if yolo_model is not None else 'Not ready'}")
        self.after(1000, self._update_yolo_status)

    def select_image_and_detect(self):
        path = filedialog.askopenfilename(filetypes=[("Images","*.jpg *.png *.jpeg")])
        if not path:
            return
        threading.Thread(target=self._detect_image_thread, args=(path,), daemon=True).start()

    def _detect_image_thread(self, path):
        self.lv_results.delete(*self.lv_results.get_children())
        self.lv_results.insert('', 'end', values=("Detecting...",""))
        detections = detect_objects_image(path)
        self.lv_results.delete(*self.lv_results.get_children())
        if not detections:
            self.lv_results.insert('', 'end', values=("No detections or YOLO not ready",""))
            return
        suggestions = map_detections_to_products(detections)
        if not suggestions:
            self.lv_results.insert('', 'end', values=("No product matches found in inventory",""))
            # still show detected labels
            for d in detections:
                self.lv_results.insert('', 'end', values=(d['label'], f"{d['conf']:.2f}"))
            return
        for s in suggestions:
            p = s['product']
            score = s['score']
            self.lv_results.insert('', 'end', values=(f"{p.name} (SKU:{p.sku})", f"{score:.2f}"))

    def detect_from_webcam(self):
        threading.Thread(target=self._webcam_detect_thread, daemon=True).start()

    def _webcam_detect_thread(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Lỗi", "Không mở được webcam")
            return
        window_name = "Webcam - press q to quit, space to capture"
        cv2.namedWindow(window_name)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord(' '):
                tmp = APP_DIR / "capture_temp.jpg"
                cv2.imwrite(str(tmp), frame)
                cv2.destroyWindow(window_name)
                cap.release()
                self._detect_image_thread(str(tmp))
                return
        cap.release()
        cv2.destroyAllWindows()

    def add_selected_detection_to_cart(self):
        sel = self.lv_results.selection()
        if not sel:
            messagebox.showinfo("Chọn", "Chọn 1 hàng gợi ý")
            return
        text = self.lv_results.item(sel[0], 'values')[0]
        # parse SKU from text like "Name (SKU:xxx)"
        if "SKU:" in text:
            sku = text.split("SKU:")[-1].strip(" )")
            prod = inventory.find_by_sku(sku)
            if prod:
                self.cart.add(prod, qty=1)
                messagebox.showinfo("OK","Đã thêm vào giỏ")
                self.refresh_cart_view()
                return
        messagebox.showerror("Lỗi","Không xác định được SKU từ lựa chọn")

    def _build_pos_tab(self, frame):
        top = ttk.Frame(frame)
        top.pack(fill='x', padx=8, pady=8)
        ttk.Label(top, text="Scan or enter SKU:").pack(side='left')
        self.ent_scan = ttk.Entry(top)
        self.ent_scan.pack(side='left')
        ttk.Button(top, text="Add by SKU", command=self.add_by_sku_from_entry).pack(side='left', padx=4)
        ttk.Button(top, text="Refresh Products", command=self.refresh_products).pack(side='left', padx=4)

        mid = ttk.Frame(frame)
        mid.pack(fill='both', expand=True, padx=8, pady=8)
        self.tree_cart = ttk.Treeview(mid, columns=('sku','name','price','qty','subtotal'), show='headings')
        for c in ('sku','name','price','qty','subtotal'):
            self.tree_cart.heading(c, text=c)
            self.tree_cart.column(c, width=120)
        self.tree_cart.pack(fill='both', expand=True)

        bottom = ttk.Frame(frame)
        bottom.pack(fill='x', padx=8, pady=8)
        self.lbl_total = ttk.Label(bottom, text="Total: 0.0")
        self.lbl_total.pack(side='left')
        ttk.Button(bottom, text="Remove Selected", command=self.remove_selected_cart).pack(side='left', padx=4)
        ttk.Button(bottom, text="Clear Cart", command=self.clear_cart).pack(side='left', padx=4)
        ttk.Button(bottom, text="Checkout", command=self.checkout).pack(side='right')

        self.refresh_cart_view()

    def add_by_sku_from_entry(self):
        sku = self.ent_scan.get().strip()
        if not sku:
            return
        p = inventory.find_by_sku(sku)
        if not p:
            messagebox.showerror("Lỗi", "Không tìm thấy SKU")
            return
        self.cart.add(p, qty=1)
        self.refresh_cart_view()

    def refresh_cart_view(self):
        self.tree_cart.delete(*self.tree_cart.get_children())
        for it in self.cart.items:
            subtotal = it['price'] * it['qty']
            self.tree_cart.insert('', 'end', values=(it['sku'], it['name'], f"{it['price']:.2f}", it['qty'], f"{subtotal:.2f}"))
        total = self.cart.total()
        self.lbl_total.config(text=f"Total: {total:.2f}")

    def remove_selected_cart(self):
        sel = self.tree_cart.selection()
        if not sel:
            return
        sku = self.tree_cart.item(sel[0], 'values')[0]
        self.cart.remove(sku)
        self.refresh_cart_view()

    def clear_cart(self):
        self.cart.clear()
        self.refresh_cart_view()

    def checkout(self):
        total = self.cart.total()
        if total <= 0:
            messagebox.showinfo("Empty", "Giỏ hàng rỗng")
            return
        sale_id = inventory.save_sale(self.cart.items, total)
        receipt = f"Sale ID: {sale_id}\nTime: {datetime.now()}\n\n"
        for it in self.cart.items:
            receipt += f"{it['name']} x{it['qty']} @ {it['price']:.2f} = {it['qty']*it['price']:.2f}\n"
        receipt += f"\nTotal: {total:.2f}"
        messagebox.showinfo("Checkout", receipt)
        self.cart.clear()
        self.refresh_cart_view()

if __name__ == "__main__":
    app = POSApp()
    app.mainloop()
