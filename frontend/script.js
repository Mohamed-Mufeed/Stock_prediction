document.addEventListener('DOMContentLoaded', () => {
    const predictBtn = document.getElementById('predict-btn');
    const tickerInput = document.getElementById('ticker-input');
    const chartCtx = document.getElementById('priceChart').getContext('2d');
    const loader = document.getElementById('loader');
    const errorMessage = document.getElementById('error-message');
    
    let priceChart; // Variable to hold the chart instance

    predictBtn.addEventListener('click', handlePrediction);
    tickerInput.addEventListener('keypress', (event) => {
        if (event.key === 'Enter') {
            handlePrediction();
        }
    });

    async function handlePrediction() {
        const ticker = tickerInput.value.trim().toUpperCase();
        if (!ticker) {
            showError('Please enter a stock ticker.');
            return;
        }

        showLoader(true);
        hideError();
        
        try {
            // Fetch data from our Flask backend
            const response = await fetch(`http://127.0.0.1:5000/predict?ticker=${ticker}`);
            const data = await response.json();

            if (!response.ok || data.error) {
                throw new Error(data.error || 'Failed to fetch prediction data.');
            }
            
            renderChart(data, ticker);

        } catch (error) {
            showError(error.message);
        } finally {
            showLoader(false);
        }
    }

    function renderChart(data, ticker) {
        // Prepare historical data
        const historicalLabels = Object.keys(data.historical);
        const historicalPrices = Object.values(data.historical);

        // Prepare prediction data
        const predictionLabels = Object.keys(data.prediction);
        const predictionPrices = Object.values(data.prediction);
        
        // Combine all labels and data for a continuous line
        const allLabels = [...historicalLabels, ...predictionLabels];
        const historicalDataset = [...historicalPrices, ...Array(predictionPrices.length).fill(null)];
        const predictionDataset = [...Array(historicalPrices.length - 1).fill(null), historicalPrices[historicalPrices.length-1], ...predictionPrices];


        if (priceChart) {
            priceChart.destroy(); // Destroy old chart before creating a new one
        }
        
        priceChart = new Chart(chartCtx, {
            type: 'line',
            data: {
                labels: allLabels,
                datasets: [
                    {
                        label: `${ticker} Historical Price`,
                        data: historicalDataset,
                        borderColor: '#1a73e8',
                        backgroundColor: 'rgba(26, 115, 232, 0.1)',
                        fill: true,
                        tension: 0.1
                    },
                    {
                        label: 'Predicted Price',
                        data: predictionDataset,
                        borderColor: '#d93025',
                        borderDash: [5, 5], // Dashed line for prediction
                        tension: 0.1
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: {
                        title: { display: true, text: 'Date' }
                    },
                    y: {
                        title: { display: true, text: 'Price (USD)' }
                    }
                }
            }
        });
    }

    function showLoader(isLoading) {
        loader.style.display = isLoading ? 'block' : 'none';
    }

    function showError(message) {
        errorMessage.textContent = message;
    }

    function hideError() {
        errorMessage.textContent = '';
    }
});