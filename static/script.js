let currentCrop = "general crops";
let currentWeather = "normal weather";
let cropChartInstance = null;

// Simple markdown cleaner for **bold** and *bullets*
function formatBotText(text) {
    const escaped = text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
    return escaped
        .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
        .replace(/^\* /gm, "• ");
}

// Fetch live weather
document.getElementById("weatherBtn").addEventListener("click", async () => {
    const city = document.getElementById("cityInput").value.trim();
    if (!city) return alert("Please enter a city name.");

    const res = await fetch(`/weather?city=${encodeURIComponent(city)}`);
    const data = await res.json();

    if (data.error) {
        alert(data.error);
        return;
    }

    document.getElementById("wCity").textContent = data.city;
    document.getElementById("wTemp").textContent = `${data.temperature}°C`;
    document.getElementById("wDesc").textContent = data.description;
    document.getElementById("wHum").textContent = `${data.humidity}%`;
    document.getElementById("weatherResult").classList.remove("hidden");

    document.getElementById("temperature").value = data.temperature;
    document.getElementById("humidity").value = data.humidity;
    currentWeather = `${data.description}, ${data.temperature}°C, ${data.humidity}% humidity in ${data.city}`;
});

// Predict crop + update Chart.js graph
document.getElementById("cropForm").addEventListener("submit", async (e) => {
    e.preventDefault();

    const payload = {
        N: document.getElementById("N").value,
        P: document.getElementById("P").value,
        K: document.getElementById("K").value,
        ph: document.getElementById("ph").value,
        temperature: document.getElementById("temperature").value,
        humidity: document.getElementById("humidity").value,
        rainfall: document.getElementById("rainfall").value,
    };

    const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (data.error) {
        alert(data.error);
        return;
    }

    currentCrop = data.best_crop;
    const list = document.getElementById("cropList");
    list.innerHTML = "";

    data.recommendations.forEach((item, idx) => {
        const div = document.createElement("div");
        div.className = "crop-item";
        div.innerHTML = `<span><strong>#${idx + 1} ${item.crop}</strong></span><span class="badge">${item.confidence}% match</span>`;
        list.appendChild(div);
    });

    // Render bar chart
    const ctx = document.getElementById("cropChart").getContext("2d");
    if (cropChartInstance) cropChartInstance.destroy();

    cropChartInstance = new Chart(ctx, {
        type: "bar",
        data: {
            labels: data.recommendations.map(r => r.crop),
            datasets: [{
                label: "Confidence (%)",
                data: data.recommendations.map(r => r.confidence),
                backgroundColor: ["#1b5e20", "#43a047", "#81c784"],
                borderRadius: 6,
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { beginAtZero: true, max: 100 }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });

    document.getElementById("predictionResult").classList.remove("hidden");
});

// Chat with Agri-AI
document.getElementById("chatForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("chatInput");
    const message = input.value.trim();
    if (!message) return;

    appendMessage(message, "user");
    input.value = "";

    const thinking = appendMessage("Soch raha hoon...", "bot");

    try {
        const res = await fetch("/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                message,
                crop: currentCrop,
                weather: currentWeather,
            }),
        });
        const data = await res.json();
        const raw = data.reply || data.error || "No response received.";
        thinking.innerHTML = formatBotText(raw);
    } catch (err) {
        thinking.textContent = "Server error. Check if Flask is running.";
    }
});

function appendMessage(text, sender) {
    const box = document.getElementById("chatBox");
    const div = document.createElement("div");
    div.className = `msg ${sender}`;
    div.textContent = text;
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
    return div;
}