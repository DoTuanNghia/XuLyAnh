// ===== Canvas =====
let canvas = document.getElementById("canvas");
let ctx = canvas.getContext("2d");
let drawing = false;

canvas.addEventListener("mousedown", () => drawing = true);
canvas.addEventListener("mouseup", () => drawing = false);
canvas.addEventListener("mousemove", draw);

function draw(e) {
    if (!drawing) return;
    ctx.fillStyle = "black";
    ctx.beginPath();
    ctx.arc(e.offsetX, e.offsetY, 12, 0, Math.PI * 2);
    ctx.fill();
}

function clearCanvas() {
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}


// ===== CALL API: Canvas =====
async function predictCanvas() {
    let dataURL = canvas.toDataURL();

    let res = await fetch("/api/predict_canvas", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataURL })
    });

    let json = await res.json();
    updateResult(json);
}


// ===== CALL API: Upload =====
async function predictUpload() {
    let file = document.querySelector("#fileInput").files[0];
    if (!file) return alert("Chọn ảnh!");

    let form = new FormData();
    form.append("file", file);

    let res = await fetch("/api/predict_upload", {
        method: "POST",
        body: form
    });

    let json = await res.json();
    updateResult(json);
}


function updateResult(res) {
    document.getElementById("result").innerHTML =
        `Kết quả: <b>${res.label}</b> — Độ tin cậy: ${(res.confidence * 100).toFixed(1)}%`;
}

// Clear canvas when load
clearCanvas();
