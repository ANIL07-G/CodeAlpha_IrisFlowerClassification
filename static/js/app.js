// Global State Management
const state = {
    dataset: null,
    activeTab: 'dataset',
    currentModel: 'knn',
    datasetChart: null,
    boundaryChart: null,
    boundaryData: null, // Stores grid boundaries
    speciesColors: {
        'setosa': 'rgba(251, 113, 133, 1)',   // #fb7185
        'versicolor': 'rgba(52, 211, 153, 1)',  // #34d399
        'virginica': 'rgba(96, 165, 250, 1)'   // #60a5fa
    },
    speciesColorsAlpha: {
        0: 'rgba(251, 113, 133, 0.45)', // Setosa alpha
        1: 'rgba(52, 211, 153, 0.45)',  // Versicolor alpha
        2: 'rgba(96, 165, 250, 0.45)'   // Virginica alpha
    }
};

// Document Elements
document.addEventListener('DOMContentLoaded', () => {
    initApp();
});

function initApp() {
    // Icons initialization
    lucide.createIcons();
    
    // Set up tabs navigation
    setupTabs();
    
    // Set up form-hyperparameter syncs
    setupHyperparameterControls();
    
    // Load dataset and precheck
    loadDatasetData();
    
    // Handle training form submission
    document.getElementById('train-form').addEventListener('submit', handleTrainingSubmit);
    
    // Handle manual predict inputs
    setupPredictorListeners();

    // Trigger initial default model training to fetch accuracy
    trainCurrentModel(true);
}

// Sidebar & Page Tabs setup
function setupTabs() {
    const navItems = document.querySelectorAll('.nav-item');
    const tabPanes = document.querySelectorAll('.tab-pane');
    
    // Page Title & Header Desc configurations
    const pageHeaders = {
        'dataset': {
            title: 'Dataset Explorer',
            desc: 'Analyze and visualize the distributions, relationships, and stats of the classic Iris dataset.'
        },
        'training': {
            title: 'Model Training Studio',
            desc: 'Choose a classifier, tune hyperparameters, train the model, and review accuracy metrics.'
        },
        'boundaries': {
            title: 'Decision Boundary visualizer',
            desc: 'Examine partition limits in real-time. See how models carve up feature coordinate spaces.'
        },
        'predictor': {
            title: 'Real-time classification',
            desc: 'Slide flower dimensions to run live predictions. Inspect matching confidence levels.'
        },
        'education': {
            title: 'ML Learning Center',
            desc: 'Learn the primary ideas in supervised classification, accuracy metrics, and visual explanations.'
        }
    };

    navItems.forEach(item => {
        item.addEventListener('click', (e) => {
            const btn = e.currentTarget;
            const targetTab = btn.getAttribute('data-tab');
            
            // Toggle active sidebar items
            navItems.forEach(n => n.classList.remove('active'));
            btn.classList.add('active');
            
            // Toggle tab panes
            tabPanes.forEach(pane => {
                pane.classList.remove('active');
                if (pane.id === `tab-${targetTab}`) {
                    pane.classList.add('active');
                }
            });
            
            // Update Headers
            document.getElementById('page-title').textContent = pageHeaders[targetTab].title;
            document.getElementById('page-desc').textContent = pageHeaders[targetTab].desc;
            
            state.activeTab = targetTab;
            
            // Redraw charts if necessary to fix sizing issues
            if (targetTab === 'dataset' && state.datasetChart) {
                state.datasetChart.resize();
            }
            if (targetTab === 'boundaries') {
                if (state.boundaryChart) {
                    state.boundaryChart.resize();
                }
                // Reload boundary plot
                updateBoundaryRegionPlot();
            }
        });
    });
}

// Hyperparameters control handlers
function setupHyperparameterControls() {
    const selectModel = document.getElementById('select-model-type');
    const paramSections = {
        'knn': document.getElementById('params-knn'),
        'decision_tree': document.getElementById('params-decision_tree'),
        'logistic_regression': document.getElementById('params-logistic_regression'),
        'svm': document.getElementById('params-svm')
    };

    // Toggle active sections
    selectModel.addEventListener('change', (e) => {
        const val = e.target.value;
        state.currentModel = val;
        
        Object.keys(paramSections).forEach(modelK => {
            if (modelK === val) {
                paramSections[modelK].classList.remove('hidden');
            } else {
                paramSections[modelK].classList.add('hidden');
            }
        });
    });

    // Test Size Slider Label Sync
    const sliderTestSize = document.getElementById('input-test-size');
    const labelTestSize = document.getElementById('val-test-size');
    sliderTestSize.addEventListener('input', (e) => {
        labelTestSize.textContent = `${e.target.value}%`;
    });

    // KNN Neighbors Slider Label Sync
    const sliderNeighbors = document.getElementById('input-knn-neighbors');
    const labelNeighbors = document.getElementById('val-knn-neighbors');
    sliderNeighbors.addEventListener('input', (e) => {
        labelNeighbors.textContent = e.target.value;
    });

    // Decision Tree Max Depth Slider & Unlimited Checkbox Sync
    const sliderDepth = document.getElementById('input-dt-depth');
    const labelDepth = document.getElementById('val-dt-depth');
    const cbUnlimited = document.getElementById('check-dt-unlimited');
    
    // Set initial
    if (cbUnlimited.checked) {
        sliderDepth.disabled = true;
        labelDepth.textContent = "Unlimited";
    }

    sliderDepth.addEventListener('input', (e) => {
        labelDepth.textContent = e.target.value;
    });

    cbUnlimited.addEventListener('change', (e) => {
        if (e.target.checked) {
            sliderDepth.disabled = true;
            labelDepth.textContent = "Unlimited";
        } else {
            sliderDepth.disabled = false;
            labelDepth.textContent = sliderDepth.value;
        }
    });

    // Logistic Regression C scale mapper
    const sliderLRC = document.getElementById('input-lr-c');
    const labelLRC = document.getElementById('val-lr-c');
    const mapLogScale = (val) => {
        return Math.pow(10, parseInt(val)).toFixed(Math.abs(val) > 2 ? 3 : 2);
    };
    sliderLRC.addEventListener('input', (e) => {
        labelLRC.textContent = mapLogScale(e.target.value);
    });

    // SVM C scale mapper
    const sliderSVMC = document.getElementById('input-svm-c');
    const labelSVMC = document.getElementById('val-svm-c');
    sliderSVMC.addEventListener('input', (e) => {
        labelSVMC.textContent = mapLogScale(e.target.value);
    });
}

// Fetch general dataset info
async function loadDatasetData() {
    try {
        const res = await fetch('/api/dataset');
        const data = await res.json();
        state.dataset = data;
        
        // Populate X/Y select choices (Dataset Tab & Boundary Tab)
        populateAxisOptions('select-x-axis', data.features, 0); // sepal_length
        populateAxisOptions('select-y-axis', data.features, 1); // sepal_width
        
        populateAxisOptions('boundary-select-x', data.features, 2); // petal_length
        populateAxisOptions('boundary-select-y', data.features, 3); // petal_width

        // Populate Stats Table
        populateStatsTable(data.stats, data.original_features);
        
        // Render Initial Scatter Chart
        renderDatasetScatterChart();

        // Listen for axis changes
        document.getElementById('select-x-axis').addEventListener('change', renderDatasetScatterChart);
        document.getElementById('select-y-axis').addEventListener('change', renderDatasetScatterChart);
        
        document.getElementById('boundary-select-x').addEventListener('change', updateBoundaryRegionPlot);
        document.getElementById('boundary-select-y').addEventListener('change', updateBoundaryRegionPlot);

    } catch (e) {
        console.error("Error loading dataset:", e);
    }
}

function populateAxisOptions(selectId, features, defaultIdx) {
    const select = document.getElementById(selectId);
    select.innerHTML = '';
    
    features.forEach((feat, idx) => {
        const option = document.createElement('option');
        option.value = idx;
        option.textContent = feat.replace(/_/g, ' ');
        if (idx === defaultIdx) {
            option.selected = true;
        }
        select.appendChild(option);
    });
}

function populateStatsTable(stats, origNames) {
    const tbody = document.getElementById('stats-table-body');
    tbody.innerHTML = '';
    
    Object.keys(stats).forEach((key, idx) => {
        const row = document.createElement('tr');
        const item = stats[key];
        
        row.innerHTML = `
            <td><strong>${origNames[idx]}</strong></td>
            <td>${item.min.toFixed(2)}</td>
            <td>${item.max.toFixed(2)}</td>
            <td>${item.mean.toFixed(2)}</td>
            <td>${item.std.toFixed(2)}</td>
        `;
        tbody.appendChild(row);
    });
}

// Chart.js Dataset Explorer Scatter logic
function renderDatasetScatterChart() {
    const xIdx = parseInt(document.getElementById('select-x-axis').value);
    const yIdx = parseInt(document.getElementById('select-y-axis').value);
    
    const xName = state.dataset.features[xIdx];
    const yName = state.dataset.features[yIdx];
    const origXName = state.dataset.original_features[xIdx];
    const origYName = state.dataset.original_features[yIdx];
    
    // Split points into three categories
    const datasets = {
        'setosa': [],
        'versicolor': [],
        'virginica': []
    };
    
    state.dataset.data.forEach(item => {
        const pt = { x: item[xName], y: item[yName], id: item.id };
        datasets[item.species.toLowerCase()].push(pt);
    });
    
    const chartDataSets = Object.keys(datasets).map(key => {
        return {
            label: key.charAt(0).toUpperCase() + key.slice(1),
            data: datasets[key],
            backgroundColor: state.speciesColors[key],
            pointRadius: 6,
            pointHoverRadius: 8,
            borderWidth: 1,
            borderColor: '#070b13'
        };
    });
    
    if (state.datasetChart) {
        state.datasetChart.destroy();
    }
    
    const ctx = document.getElementById('dataset-scatter-chart').getContext('2d');
    state.datasetChart = new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: chartDataSets
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                    labels: {
                        color: '#f3f4f6',
                        font: { family: 'Outfit', size: 12 }
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const raw = context.raw;
                            return `ID: ${raw.id} | ${origXName}: ${raw.x.toFixed(1)}, ${origYName}: ${raw.y.toFixed(1)}`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: origXName + ' (cm)',
                        color: '#f3f4f6',
                        font: { family: 'Outfit', size: 13, weight: 'bold' }
                    },
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#9ca3af' }
                },
                y: {
                    title: {
                        display: true,
                        text: origYName + ' (cm)',
                        color: '#f3f4f6',
                        font: { family: 'Outfit', size: 13, weight: 'bold' }
                    },
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#9ca3af' }
                }
            }
        }
    });
}

// Training Submits & Updates
function handleTrainingSubmit(e) {
    e.preventDefault();
    trainCurrentModel(false);
}

async function trainCurrentModel(silent) {
    const btn = document.getElementById('btn-train-model');
    const origHTML = btn.innerHTML;
    
    if (!silent) {
        btn.disabled = true;
        btn.innerHTML = `<i class="pulse-dot green" style="width:12px;height:12px;"></i> Training...`;
    }
    
    // Gather params
    const modelType = state.currentModel;
    const testSize = parseFloat(document.getElementById('input-test-size').value) / 100.0;
    
    const parameters = {};
    if (modelType === 'knn') {
        parameters.n_neighbors = document.getElementById('input-knn-neighbors').value;
        parameters.weights = document.getElementById('select-knn-weights').value;
    } else if (modelType === 'decision_tree') {
        const isUnlimited = document.getElementById('check-dt-unlimited').checked;
        parameters.max_depth = isUnlimited ? null : document.getElementById('input-dt-depth').value;
        parameters.criterion = document.getElementById('select-dt-criterion').value;
    } else if (modelType === 'logistic_regression') {
        const sliderVal = document.getElementById('input-lr-c').value;
        parameters.C = Math.pow(10, parseInt(sliderVal));
    } else if (modelType === 'svm') {
        const sliderVal = document.getElementById('input-svm-c').value;
        parameters.C = Math.pow(10, parseInt(sliderVal));
        parameters.kernel = document.getElementById('select-svm-kernel').value;
    }
    
    try {
        const res = await fetch('/api/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                model_type: modelType,
                test_size: testSize,
                parameters: parameters
            })
        });
        
        const results = await res.json();
        
        // Update tags
        const labelMap = {
            'knn': 'K-Nearest Neighbors',
            'decision_tree': 'Decision Tree Classifier',
            'logistic_regression': 'Logistic Regression',
            'svm': 'Support Vector Machine'
        };
        document.getElementById('current-model-tag').textContent = labelMap[modelType];
        
        // Update Metrics Values
        updateMetricDisplay('metric-accuracy', results.accuracy);
        updateMetricDisplay('metric-f1', results.f1);
        updateMetricDisplay('metric-precision', results.precision);
        updateMetricDisplay('metric-recall', results.recall);
        
        // Render Confusion Matrix
        updateConfusionMatrix(results.confusion_matrix);
        
        // Render Class metrics breakdown table
        updateClassMetricsTable(results.class_metrics);
        
        // Populate test prediction items
        updateTestSamplesTable(results.test_samples);
        
        // Re-trigger live prediction with current model
        predictLiveClassifications();
        
        // Reset button
        if (!silent) {
            btn.disabled = false;
            btn.innerHTML = origHTML;
        }
        
    } catch (e) {
        console.error("Failed model training:", e);
        if (!silent) {
            btn.disabled = false;
            btn.innerHTML = origHTML;
            alert("Error training model. Check backend server console.");
        }
    }
}

function updateMetricDisplay(elementId, val) {
    document.getElementById(elementId).textContent = (val * 100).toFixed(1) + "%";
}

function updateConfusionMatrix(cm) {
    // cm is [ [r0c0, r0c1, r0c2], [r1c0, ...], ... ]
    // Each row represents Actual, column is Predicted
    // We calculate cell background opacity relative to accuracy per row (diagonal counts should have highest opacity)
    for(let r = 0; r < 3; r++) {
        const rowSum = cm[r][0] + cm[r][1] + cm[r][2];
        for(let c = 0; c < 3; c++) {
            const cell = document.getElementById(`cm-${r}-${c}`);
            const val = cm[r][c];
            cell.textContent = val;
            
            // Style background scale
            if (rowSum === 0) {
                cell.style.backgroundColor = "transparent";
            } else {
                const ratio = val / rowSum;
                if (r === c) {
                    // Correct cells
                    cell.style.backgroundColor = `rgba(0, 229, 163, ${Math.max(0.08, ratio * 0.7)})`;
                    cell.style.color = ratio > 0.4 ? '#000' : '#fff';
                    cell.style.borderColor = `rgba(0, 229, 163, ${ratio * 0.4})`;
                } else {
                    // Misclassification cells
                    cell.style.backgroundColor = val > 0 ? `rgba(251, 113, 133, ${Math.max(0.1, ratio * 0.6)})` : 'rgba(255,255,255,0.02)';
                    cell.style.color = '#fff';
                    cell.style.borderColor = val > 0 ? `rgba(251, 113, 133, 0.3)` : 'rgba(255,255,255,0.05)';
                }
            }
        }
    }
}

function updateClassMetricsTable(classMetrics) {
    const tbody = document.getElementById('class-metrics-body');
    tbody.innerHTML = '';
    
    Object.keys(classMetrics).forEach(key => {
        const data = classMetrics[key];
        const row = document.createElement('tr');
        
        row.innerHTML = `
            <td><span class="species-badge ${key.toLowerCase()}">${key}</span></td>
            <td><strong>${(data.precision * 100).toFixed(1)}%</strong></td>
            <td><strong>${(data.recall * 100).toFixed(1)}%</strong></td>
            <td><strong>${(data.f1 * 100).toFixed(1)}%</strong></td>
            <td>${data.support}</td>
        `;
        tbody.appendChild(row);
    });
}

function updateTestSamplesTable(samples) {
    const tbody = document.getElementById('test-samples-body');
    tbody.innerHTML = '';
    
    samples.forEach(s => {
        const row = document.createElement('tr');
        
        // Find max probability index for display formatting
        const maxProb = Math.max(...s.probabilities);
        const formatProb = (maxProb * 100).toFixed(0) + "%";
        
        row.innerHTML = `
            <td>${s.sepal_length.toFixed(1)}</td>
            <td>${s.sepal_width.toFixed(1)}</td>
            <td>${s.petal_length.toFixed(1)}</td>
            <td>${s.petal_width.toFixed(1)}</td>
            <td><span class="species-badge ${s.actual.toLowerCase()}">${s.actual}</span></td>
            <td><span class="species-badge ${s.predicted.toLowerCase()}">${s.predicted}</span></td>
            <td><span class="badge-value">${formatProb}</span></td>
            <td class="${s.correct ? 'correct-tag' : 'wrong-tag'}">
                <i data-lucide="${s.correct ? 'check-circle' : 'x-circle'}" style="width:16px;height:16px;"></i>
            </td>
        `;
        tbody.appendChild(row);
    });
    
    lucide.createIcons();
}

// Boundaries Grid fetching and logic
async function updateBoundaryRegionPlot() {
    if (state.activeTab !== 'boundaries') return;
    
    const xIdx = parseInt(document.getElementById('boundary-select-x').value);
    const yIdx = parseInt(document.getElementById('boundary-select-y').value);
    
    try {
        const res = await fetch('/api/decision_boundary', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ x_idx: xIdx, y_idx: yIdx })
        });
        
        const boundaryData = await res.json();
        if (boundaryData.error) {
            console.error("Boundary calculations error:", boundaryData.error);
            return;
        }
        
        state.boundaryData = boundaryData;
        
        // Redraw Chart
        renderBoundaryScatterChart(xIdx, yIdx);
        
    } catch(e) {
        console.error("Error setting up boundaries:", e);
    }
}

// Chart.js logic with Background decision grid painting plugin
function renderBoundaryScatterChart(xIdx, yIdx) {
    const data = state.boundaryData;
    const xName = state.dataset.features[xIdx];
    const yName = state.dataset.features[yIdx];
    const origXName = state.dataset.original_features[xIdx];
    const origYName = state.dataset.original_features[yIdx];
    
    // We will slice the dataset coordinates for drawing scatter dots
    const scatterSets = {
        'setosa': [],
        'versicolor': [],
        'virginica': []
    };
    
    state.dataset.data.forEach(item => {
        scatterSets[item.species.toLowerCase()].push({
            x: item[xName],
            y: item[yName]
        });
    });
    
    const chartDatasets = Object.keys(scatterSets).map(key => {
        return {
            label: key.charAt(0).toUpperCase() + key.slice(1),
            data: scatterSets[key],
            borderColor: '#ffffff',
            borderWidth: 1.5,
            backgroundColor: state.speciesColors[key],
            pointRadius: 6,
            pointHoverRadius: 8
        };
    });
    
    if (state.boundaryChart) {
        state.boundaryChart.destroy();
    }
    
    // Custom Plugin to draw decision boundary pixels
    const boundaryBackgroundPlugin = {
        id: 'boundaryBackground',
        beforeDatasetsDraw(chart) {
            const ctx = chart.ctx;
            const xCoords = data.x_coords;
            const yCoords = data.y_coords;
            const predictions = data.predictions;
            
            const xLength = xCoords.length;
            const yLength = yCoords.length;
            
            // Calculate step bounds in dataset values
            const dx = xCoords[1] - xCoords[0];
            const dy = yCoords[1] - yCoords[0];
            
            // Redraw blocks on back canvas
            for (let j = 0; j < yLength; j++) {
                for (let i = 0; i < xLength; i++) {
                    const predClass = predictions[j][i];
                    
                    // Retrieve cell edges
                    const xStart = xCoords[i] - dx / 2;
                    const xEnd = xCoords[i] + dx / 2;
                    const yStart = yCoords[j] - dy / 2;
                    const yEnd = yCoords[j] + dy / 2;
                    
                    // Core scales conversions
                    const xPxStart = chart.scales.x.getPixelForValue(xStart);
                    const xPxEnd = chart.scales.x.getPixelForValue(xEnd);
                    const yPxStart = chart.scales.y.getPixelForValue(yStart);
                    const yPxEnd = chart.scales.y.getPixelForValue(yEnd);
                    
                    // Fill cell
                    ctx.fillStyle = state.speciesColorsAlpha[predClass];
                    ctx.fillRect(
                        xPxStart,
                        yPxEnd, // Canvas starts from Top left, chart goes bottom up, so yPxEnd is smaller value (top)
                        xPxEnd - xPxStart,
                        yPxStart - yPxEnd
                    );
                }
            }
        }
    };
    
    const xMin = Math.min(...data.x_coords);
    const xMax = Math.max(...data.x_coords);
    const yMin = Math.min(...data.y_coords);
    const yMax = Math.max(...data.y_coords);
    
    const ctx = document.getElementById('boundary-scatter-chart').getContext('2d');
    state.boundaryChart = new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: chartDatasets
        },
        plugins: [boundaryBackgroundPlugin],
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: '#f3f4f6',
                        font: { family: 'Outfit', size: 11 }
                    }
                }
            },
            scales: {
                x: {
                    min: xMin,
                    max: xMax,
                    title: {
                        display: true,
                        text: origXName + ' (cm)',
                        color: '#f3f4f6',
                        font: { family: 'Outfit', size: 12, weight: 'bold' }
                    },
                    grid: { color: 'rgba(255,255,255,0.03)' },
                    ticks: { color: '#9ca3af' }
                },
                y: {
                    min: yMin,
                    max: yMax,
                    title: {
                        display: true,
                        text: origYName + ' (cm)',
                        color: '#f3f4f6',
                        font: { family: 'Outfit', size: 12, weight: 'bold' }
                    },
                    grid: { color: 'rgba(255,255,255,0.03)' },
                    ticks: { color: '#9ca3af' }
                }
            }
        }
    });
}

// Predictor tab functions
function setupPredictorListeners() {
    const sliders = [
        { id: 'predict-sepal-length', valId: 'val-p-sepal-length' },
        { id: 'predict-sepal-width', valId: 'val-p-sepal-width' },
        { id: 'predict-petal-length', valId: 'val-p-petal-length' },
        { id: 'predict-petal-width', valId: 'val-p-petal-width' }
    ];
    
    sliders.forEach(slide => {
        const sliderInput = document.getElementById(slide.id);
        const spanVal = document.getElementById(slide.valId);
        
        sliderInput.addEventListener('input', (e) => {
            spanVal.textContent = parseFloat(e.target.value).toFixed(1);
            predictLiveClassifications();
        });
    });
}

async function predictLiveClassifications() {
    const sl = parseFloat(document.getElementById('predict-sepal-length').value);
    const sw = parseFloat(document.getElementById('predict-sepal-width').value);
    const pl = parseFloat(document.getElementById('predict-petal-length').value);
    const pw = parseFloat(document.getElementById('predict-petal-width').value);
    
    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                sepal_length: sl,
                sepal_width: sw,
                petal_length: pl,
                petal_width: pw
            })
        });
        
        const data = await res.json();
        if (data.error) {
            console.error("Prediction Error:", data.error);
            return;
        }
        
        // Update Output Display
        const cleanName = data.prediction.charAt(0).toUpperCase() + data.prediction.slice(1);
        const displaySpan = document.getElementById('pred-class-output');
        displaySpan.textContent = cleanName;
        
        // Remove old classes
        displaySpan.className = "prediction-output-name";
        const iconWrapper = document.getElementById('pred-flower-icon');
        iconWrapper.className = "flower-icon-wrap";
        
        // Apply species neon colors
        if (data.prediction === 'setosa') {
            displaySpan.classList.add('setosa-color');
            iconWrapper.classList.add('setosa-icon');
        } else if (data.prediction === 'versicolor') {
            displaySpan.classList.add('versicolor-color');
            iconWrapper.classList.add('versicolor-icon');
        } else if (data.prediction === 'virginica') {
            displaySpan.classList.add('virginica-color');
            iconWrapper.classList.add('virginica-icon');
        }
        
        // Update Confidence Bars
        data.probabilities.forEach((prob, idx) => {
            const pct = (prob * 100).toFixed(0);
            document.getElementById(`prob-val-${idx}`).textContent = `${pct}%`;
            document.getElementById(`prob-bar-${idx}`).style.width = `${pct}%`;
        });
        
    } catch(e) {
        console.error("Live predict API failure:", e);
    }
}
