// Live Simulation JavaScript
let simulationInterval = null;
let currentIndex = 0;
let isPaused = false;
let totalSamples = 0;
let processedCount = 0;
let correctPredictions = 0;
let totalConfidence = 0;
let historyData = [];

// DOM Elements
const startBtn = document.getElementById('startBtn');
const pauseBtn = document.getElementById('pauseBtn');
const stopBtn = document.getElementById('stopBtn');
const modelSelect = document.getElementById('modelSelect');
const speedControl = document.getElementById('speedControl');
const speedValue = document.getElementById('speedValue');
const progressBar = document.getElementById('progressBar');
const currentPrediction = document.getElementById('currentPrediction');
const historyTable = document.getElementById('historyTable');

// Statistics Elements
const totalSamplesEl = document.getElementById('totalSamples');
const processedEl = document.getElementById('processed');
const accuracyEl = document.getElementById('accuracy');
const avgConfidenceEl = document.getElementById('avgConfidence');

// Speed Control
speedControl.addEventListener('input', function () {
    speedValue.textContent = this.value;
    if (simulationInterval && !isPaused) {
        stopSimulation();
        startSimulation();
    }
});

// Start Button
startBtn.addEventListener('click', async function () {
    if (currentIndex === 0) {
        // First time starting
        const model = modelSelect.value;

        try {
            const response = await fetch('/api/simulation/start', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ model: model })
            });

            const data = await response.json();

            if (data.success) {
                totalSamples = data.total_samples;
                totalSamplesEl.textContent = totalSamples;
                startSimulation();
            } else {
                alert('Error: ' + data.error);
            }
        } catch (error) {
            alert('Error starting simulation: ' + error.message);
        }
    } else if (isPaused) {
        // Resume from pause
        isPaused = false;
        startSimulation();
    } else {
        startSimulation();
    }
});

// Pause Button
pauseBtn.addEventListener('click', function () {
    isPaused = true;
    clearInterval(simulationInterval);
    startBtn.disabled = false;
    pauseBtn.disabled = true;
    startBtn.innerHTML = '<i class="fas fa-play"></i> Resume';
});

// Stop Button
stopBtn.addEventListener('click', function () {
    stopSimulation();
    resetSimulation();
});

function startSimulation() {
    startBtn.disabled = true;
    pauseBtn.disabled = false;
    stopBtn.disabled = false;
    modelSelect.disabled = true;

    const speed = parseInt(speedControl.value);

    simulationInterval = setInterval(async () => {
        if (currentIndex >= totalSamples) {
            stopSimulation();
            showCompletionMessage();
            return;
        }

        await fetchPrediction(currentIndex);
        currentIndex++;
    }, speed);
}

function stopSimulation() {
    clearInterval(simulationInterval);
    simulationInterval = null;
}

function resetSimulation() {
    currentIndex = 0;
    processedCount = 0;
    correctPredictions = 0;
    totalConfidence = 0;
    historyData = [];
    isPaused = false;

    startBtn.disabled = false;
    pauseBtn.disabled = true;
    stopBtn.disabled = true;
    modelSelect.disabled = false;
    startBtn.innerHTML = '<i class="fas fa-play"></i> Start Simulation';

    processedEl.textContent = '0';
    accuracyEl.textContent = '0%';
    avgConfidenceEl.textContent = '0%';
    progressBar.style.width = '0%';
    progressBar.textContent = '0%';

    historyTable.innerHTML = '<tr><td colspan="5" class="text-center text-muted">No data yet...</td></tr>';
    currentPrediction.innerHTML = `
        <h4><i class="fas fa-satellite-dish"></i> Current Sample</h4>
        <p class="text-muted">Start the simulation to see live predictions</p>
    `;
}

async function fetchPrediction(index) {
    const model = modelSelect.value;

    try {
        const response = await fetch(`/api/simulation/predict/${index}?model=${model}`);
        const data = await response.json();

        if (data.error) {
            if (data.completed) {
                stopSimulation();
                showCompletionMessage();
            } else {
                console.error('Error:', data.error);
            }
            return;
        }

        processedCount++;
        totalConfidence += data.confidence;

        if (data.correct === true) {
            correctPredictions++;
        }

        updateStatistics(data);
        updateCurrentPrediction(data);
        updateHistory(data);
        updateProgress(data);

    } catch (error) {
        console.error('Error fetching prediction:', error);
    }
}

function updateStatistics(data) {
    processedEl.textContent = processedCount;

    if (data.correct !== null) {
        const accuracy = (correctPredictions / processedCount * 100).toFixed(2);
        accuracyEl.textContent = accuracy + '%';
    } else {
        accuracyEl.textContent = 'N/A';
    }

    const avgConf = (totalConfidence / processedCount).toFixed(2);
    avgConfidenceEl.textContent = avgConf + '%';
}

function updateCurrentPrediction(data) {
    const isCorrect = data.correct;
    const statusColor = isCorrect === true ? '#27ae60' : isCorrect === false ? '#e74c3c' : '#f39c12';
    const statusIcon = isCorrect === true ? 'check-circle' : isCorrect === false ? 'times-circle' : 'question-circle';
    const statusText = isCorrect === true ? 'Correct' : isCorrect === false ? 'Incorrect' : 'Unknown';

    currentPrediction.innerHTML = `
        <h4><i class="fas fa-satellite-dish"></i> Sample #${data.index + 1}</h4>
        <div class="row mt-4">
            <div class="col-md-4">
                <h5>Prediction</h5>
                <h3>${data.prediction}</h3>
            </div>
            <div class="col-md-4">
                <h5>Actual</h5>
                <h3>${data.actual}</h3>
            </div>
            <div class="col-md-4">
                <h5>Confidence</h5>
                <h3>${data.confidence.toFixed(2)}%</h3>
            </div>
        </div>
        <div class="mt-3">
            <h4 style="color: ${statusColor}">
                <i class="fas fa-${statusIcon}"></i> ${statusText}
            </h4>
        </div>
    `;
}

function updateHistory(data) {
    historyData.unshift(data);

    // Keep only last 10 items
    if (historyData.length > 10) {
        historyData.pop();
    }

    historyTable.innerHTML = '';

    historyData.forEach((item, idx) => {
        const isCorrect = item.correct;
        const statusBadge = isCorrect === true ?
            '<span class="badge bg-success"><i class="fas fa-check"></i> Correct</span>' :
            isCorrect === false ?
                '<span class="badge bg-danger"><i class="fas fa-times"></i> Incorrect</span>' :
                '<span class="badge bg-warning"><i class="fas fa-question"></i> Unknown</span>';

        const predBadge = item.prediction.toLowerCase().includes('attack') ||
            item.prediction.toLowerCase().includes('malicious') ?
            `<span class="badge bg-danger">${item.prediction}</span>` :
            `<span class="badge bg-success">${item.prediction}</span>`;

        const row = `
            <tr class="fade-in">
                <td>${item.index + 1}</td>
                <td>${predBadge}</td>
                <td>${item.actual}</td>
                <td>
                    <div class="progress" style="height: 20px; width: 100px;">
                        <div class="progress-bar" role="progressbar" style="width: ${item.confidence}%">
                            ${item.confidence.toFixed(1)}%
                        </div>
                    </div>
                </td>
                <td>${statusBadge}</td>
            </tr>
        `;

        historyTable.innerHTML += row;
    });
}

function updateProgress(data) {
    const progress = ((data.index + 1) / data.total * 100).toFixed(2);
    progressBar.style.width = progress + '%';
    progressBar.textContent = progress + '%';
}

function showCompletionMessage() {
    const accuracy = (correctPredictions / processedCount * 100).toFixed(2);
    const avgConf = (totalConfidence / processedCount).toFixed(2);

    currentPrediction.innerHTML = `
        <h4 style="color: #27ae60;">
            <i class="fas fa-check-circle"></i> Simulation Complete!
        </h4>
        <div class="row mt-4">
            <div class="col-md-4">
                <h5>Total Processed</h5>
                <h3>${processedCount}</h3>
            </div>
            <div class="col-md-4">
                <h5>Final Accuracy</h5>
                <h3>${accuracy}%</h3>
            </div>
            <div class="col-md-4">
                <h5>Avg Confidence</h5>
                <h3>${avgConf}%</h3>
            </div>
        </div>
        <div class="mt-4">
            <button class="btn btn-primary" onclick="location.reload()">
                <i class="fas fa-redo"></i> Run Again
            </button>
        </div>
    `;

    startBtn.disabled = true;
    pauseBtn.disabled = true;
    stopBtn.disabled = true;
}
