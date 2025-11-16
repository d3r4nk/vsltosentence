from flask import Flask, render_template_string, request, jsonify
from datetime import datetime

app = Flask(__name__)
latest_label = "Chưa có dữ liệu"

HTML = """
<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>Realtime Sign Display</title>
<script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-gray-100 flex items-center justify-center h-screen">
<div class="text-center">
<h1 class="text-3xl font-bold mb-6">Ký hiệu mới nhất</h1>
<p id="label" class="text-6xl text-blue-600 font-bold">{{label}}</p>
<script>
setInterval(async ()=>{
  const res = await fetch('/get');
  const data = await res.json();
  document.getElementById('label').innerText = data.label;
}, 1000);
</script>
</div>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML, label=latest_label)

@app.route("/update", methods=["POST"])
def update():
    global latest_label
    data = request.get_json()
    latest_label = data.get("label", "No data") + f" ({datetime.now().strftime('%H:%M:%S')})"
    return jsonify({"ok": True})

@app.route("/get")
def get_label():
    return jsonify({"label": latest_label})

if __name__ == "__main__":
    print("🌐 Server running on http://172.20.10.4:5000")
    app.run(host="0.0.0.0", port=5000)