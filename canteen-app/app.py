import os
import io
import json
import base64
import random
import numpy as np
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from PIL import Image, ImageOps

# Sử dụng tf_keras để tương thích model Teachable Machine
import tf_keras
import tensorflow as tf

# Thư viện để xuất PDF
from reportlab.pdfgen import canvas

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# ─── 1. LOAD MODEL AI & LABELS ───
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "keras_model.h5")
LABEL_PATH = os.path.join(BASE_DIR, "labels.txt")

print("⏳ Đang tải mô hình AI...")
try:
    model = tf_keras.models.load_model(MODEL_PATH, compile=False)
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        # Lấy tên nhãn (vd: "0 canh_rau" -> "canh_rau")
        class_names = [line.strip().split(' ', 1)[-1].strip() for line in f.readlines()]
    print("✅ Model AI đã sẵn sàng!")
except Exception as e:
    print(f"❌ Lỗi nạp Model: {e}")

# ─── 2. BẢNG GIÁ (Giá trị chuẩn theo labels.txt) ───
PRICE_MAP = {
    "ca":               {"name": "Cá hú kho",         "price": 30000, "emoji": "🐟"},
    "canh_rau":         {"name": "Canh rau",          "price": 7000,  "emoji": "🥬"},
    "canh_chua":        {"name": "Canh chua",         "price": 10000, "emoji": "🍵"},
    "canh_chua_co_ca":  {"name": "Canh chua cá",      "price": 40000, "emoji": "🥣"},
    "com":              {"name": "Cơm trắng",         "price": 5000,  "emoji": "🍚"},
    "rau":              {"name": "Rau xào",           "price": 10000, "emoji": "🥦"},
    "dau_hu":           {"name": "Đậu hũ nhồi thịt",  "price": 15000, "emoji": "🍢"},
    "suon":             {"name": "Sườn nướng",        "price": 45000, "emoji": "🍖"},
    "thit_kho_trung":   {"name": "Thịt kho trứng",    "price": 35000, "emoji": "🥚"},
    "trung":            {"name": "Trứng chiên",       "price": 10000, "emoji": "🍳"},
    "thit_kho":         {"name": "Thịt kho tiêu",     "price": 30000, "emoji": "🥩"}
}

# ─── 3. TỌA ĐỘ 5 NGĂN KHAY CƠM (Tỉ lệ %: Trái, Trên, Phải, Dưới) ───
SLOTS_CONFIG = [
    {"id": 1, "name": "Ngăn Cơm",       "box": (0.05, 0.45, 0.48, 0.95)}, # Dưới trái (Cơm)
    {"id": 2, "name": "Món Chính",      "box": (0.52, 0.45, 0.95, 0.95)}, # Dưới phải (Thịt/Cá)
    {"id": 3, "name": "Món Phụ 1",      "box": (0.05, 0.05, 0.32, 0.40)}, # Trên trái
    {"id": 4, "name": "Món Phụ 2",      "box": (0.35, 0.05, 0.65, 0.40)}, # Trên giữa
    {"id": 5, "name": "Canh/Tráng miệng","box": (0.68, 0.05, 0.95, 0.40)} # Trên phải (Canh)
]

# ─── 4. CÁC ĐƯỜNG DẪN API CHO GIAO DIỆN ───

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/api/scan")
async def scan_tray(image: UploadFile = File(...)):
    try:
        contents = await image.read()
        full_img = Image.open(io.BytesIO(contents)).convert("RGB")
        width, height = full_img.size
        
        detected_items = []
        total_bill = 0

        # Cắt và nhận diện từng ngăn
        for slot in SLOTS_CONFIG:
            left, top, right, bottom = slot["box"]
            crop_box = (left * width, top * height, right * width, bottom * height)
            cropped_img = full_img.crop(crop_box)
            
            # Xử lý ảnh cho AI
            img_ai = ImageOps.fit(cropped_img, (224, 224), Image.Resampling.LANCZOS)
            img_array = np.asarray(img_ai).astype(np.float32)
            normalized_img = (img_array / 127.5) - 1
            data = np.expand_dims(normalized_img, axis=0)
            
            # Dự đoán
            prediction = model.predict(data, verbose=0)
            idx = np.argmax(prediction)
            conf = float(prediction[0][idx])
            
            # Chỉ lấy các món có độ chắc chắn > 45% (loại bỏ ô trống)
            if conf > 0.45:
                label_name = class_names[idx]
                info = PRICE_MAP.get(label_name, {"name": "Không rõ", "price": 0, "emoji": "🍽️"})
                
                # Nén ảnh base64 gửi về web
                buf = io.BytesIO()
                cropped_img.thumbnail((150, 150))
                cropped_img.save(buf, format="JPEG")
                img_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                
                detected_items.append({
                    "slot": slot["id"],
                    "name": info["name"],
                    "price": info["price"],
                    "emoji": info["emoji"],
                    "confidence": round(conf * 100, 1),
                    "crop_img": img_b64
                })
                total_bill += info["price"]

        return {
            "status": "ok",
            "invoice_no": f"INV-{random.randint(10000, 99999)}",
            "timestamp": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            "items": detected_items,
            "total": total_bill
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

@app.get("/api/qr")
async def generate_qr(amount: int, info: str):
    bank_id = "VCB"
    account_no = "1035401291"
    account_name = "TRAN CHI QUOC"
    qr_url = f"https://img.vietqr.io/image/{bank_id}-{account_no}-compact2.png?amount={amount}&addInfo={info}&accountName={account_name}"
    
    return {
        "qr_url": qr_url,
        "bank_config": {"bank_id": bank_id, "account_no": account_no, "account_name": account_name}
    }

@app.get("/api/bank-config")
async def get_bank():
    return {"bank_id": "VCB", "account_no": "1035401291", "account_name": "TRAN CHI QUOC"}

@app.post("/api/bank-config")
async def save_bank(bank_id: str = Form(...), account_no: str = Form(...), account_name: str = Form(...)):
    # Có thể code ghi ra file JSON tại đây nếu cần
    return {"status": "ok"}

# ─── API MỚI: XUẤT HÓA ĐƠN PDF TỪ GIAO DIỆN ───
@app.post("/api/invoice/pdf")
async def export_pdf(request: Request):
    try:
        data = await request.json()
        buffer = io.BytesIO()
        
        # Vẽ PDF cơ bản (Không dấu để tránh lỗi font chuẩn của ReportLab)
        p = canvas.Canvas(buffer)
        p.setFont("Helvetica-Bold", 16)
        p.drawString(200, 800, f"HOA DON CANTEEN: {data.get('invoice_no', '')}")
        
        p.setFont("Helvetica", 12)
        p.drawString(50, 770, f"Thoi gian: {data.get('timestamp', '')}")
        
        y = 730
        p.drawString(50, y, "Danh sach mon an:")
        y -= 25
        
        for item in data.get('items', []):
            # Lọc bỏ dấu tiếng Việt để không bị ô vuông đen trong PDF
            import unicodedata
            name_no_accent = ''.join(c for c in unicodedata.normalize('NFD', item['name']) if unicodedata.category(c) != 'Mn')
            
            p.drawString(70, y, f"Ngan {item['slot']}: {name_no_accent} - {item['price']} VND")
            y -= 20
            
        p.setFont("Helvetica-Bold", 14)
        p.drawString(50, y - 20, f"TONG TIEN: {data.get('total', 0)} VND")
        
        p.showPage()
        p.save()
        buffer.seek(0)
        
        return StreamingResponse(
            buffer, 
            media_type="application/pdf", 
            headers={"Content-Disposition": f"attachment; filename={data.get('invoice_no', 'hoadon')}.pdf"}
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8080)
