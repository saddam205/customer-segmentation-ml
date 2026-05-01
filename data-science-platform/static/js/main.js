// Main JavaScript for Data Science Platform

document.addEventListener('DOMContentLoaded', function() {
    // Initialize tooltips
    var tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'))
    var tooltipList = tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl)
    });

    // File upload preview
    const fileInput = document.getElementById('file');
    if (fileInput) {
        fileInput.addEventListener('change', function(e) {
            const fileName = e.target.files[0].name;
            const fileSize = (e.target.files[0].size / (1024 * 1024)).toFixed(2);
            
            // Update UI with file info
            const fileInfo = document.createElement('div');
            fileInfo.className = 'alert alert-info mt-2';
            fileInfo.innerHTML = `
                <i class="fas fa-file"></i> Selected: <strong>${fileName}</strong> (${fileSize} MB)
            `;
            
            const existingInfo = fileInput.parentNode.querySelector('.alert');
            if (existingInfo) {
                existingInfo.remove();
            }
            
            fileInput.parentNode.appendChild(fileInfo);
        });
    }

    // Auto-dismiss alerts after 5 seconds
    setTimeout(function() {
        const alerts = document.querySelectorAll('.alert');
        alerts.forEach(function(alert) {
            const bsAlert = new bootstrap.Alert(alert);
            bsAlert.close();
        });
    }, 5000);

    // Form validation
    const forms = document.querySelectorAll('.needs-validation');
    Array.prototype.slice.call(forms).forEach(function(form) {
        form.addEventListener('submit', function(event) {
            if (!form.checkValidity()) {
                event.preventDefault();
                event.stopPropagation();
            }
            form.classList.add('was-validated');
        }, false);
    });

    // Real-time prediction form
    const predictionForm = document.getElementById('prediction-form');
    if (predictionForm) {
        predictionForm.addEventListener('submit', function(e) {
            e.preventDefault();
            
            const formData = new FormData(predictionForm);
            const modelId = predictionForm.dataset.modelId;
            
            fetch(`/api/predict/${modelId}`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(Object.fromEntries(formData))
            })
            .then(response => response.json())
            .then(data => {
                if (data.error) {
                    alert('Error: ' + data.error);
                } else {
                    const resultDiv = document.getElementById('prediction-result');
                    resultDiv.innerHTML = `
                        <div class="prediction-result">
                            <h4>Prediction Result</h4>
                            <div class="display-4">${data.prediction}</div>
                            <p class="text-muted">Using ${data.model} (${data.type})</p>
                        </div>
                    `;
                    resultDiv.scrollIntoView({ behavior: 'smooth' });
                }
            })
            .catch(error => {
                console.error('Error:', error);
                alert('An error occurred while making the prediction.');
            });
        });
    }

    // Dataset preview toggle
    const previewToggle = document.getElementById('preview-toggle');
    if (previewToggle) {
        previewToggle.addEventListener('click', function() {
            const previewTable = document.getElementById('preview-table');
            previewTable.classList.toggle('d-none');
            this.innerHTML = previewTable.classList.contains('d-none') 
                ? '<i class="fas fa-eye"></i> Show Preview' 
                : '<i class="fas fa-eye-slash"></i> Hide Preview';
        });
    }

    // Model accuracy visualization
    const accuracyChart = document.getElementById('accuracy-chart');
    if (accuracyChart) {
        const ctx = accuracyChart.getContext('2d');
        const modelData = JSON.parse(accuracyChart.dataset.models);
        
        const labels = modelData.map(m => m.name);
        const accuracies = modelData.map(m => m.accuracy * 100);
        
        new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Accuracy (%)',
                    data: accuracies,
                    backgroundColor: accuracies.map(acc => 
                        acc >= 80 ? '#28a745' : 
                        acc >= 60 ? '#ffc107' : '#dc3545'
                    ),
                    borderColor: '#343a40',
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 100,
                        title: {
                            display: true,
                            text: 'Accuracy (%)'
                        }
                    },
                    x: {
                        title: {
                            display: true,
                            text: 'Models'
                        }
                    }
                }
            }
        });
    }
});

// Utility functions
function formatBytes(bytes, decimals = 2) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const dm = decimals < 0 ? 0 : decimals;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
}

function formatDate(dateString) {
    const date = new Date(dateString);
    return date.toLocaleDateString() + ' ' + date.toLocaleTimeString();
}

// API testing function
function testAPI(endpoint) {
    fetch(endpoint)
        .then(response => response.json())
        .then(data => {
            console.log('API Response:', data);
            alert(`API Test Successful! Retrieved ${data.length} items.`);
        })
        .catch(error => {
            console.error('API Error:', error);
            alert('API Test Failed. Check console for details.');
        });
}