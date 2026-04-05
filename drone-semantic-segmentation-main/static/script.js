document.addEventListener('DOMContentLoaded', () => {
    
    // DOM Elements
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const fileInfo = document.getElementById('fileInfo');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const btnText = analyzeBtn.querySelector('span');
    const btnLoader = document.getElementById('btnLoader');
    
    const resultsSection = document.getElementById('resultsSection');
    const resOriginal = document.getElementById('resOriginal');
    const resSemantic = document.getElementById('resSemantic');
    const resLanding = document.getElementById('resLanding');

    let selectedFile = null;

    // --- Drag and Drop Handlers ---
    
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.remove('dragover');
        });
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    });

    // --- Click to Upload ---
    
    dropZone.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', function() {
        handleFiles(this.files);
    });

    function handleFiles(files) {
        if (files.length > 0) {
            const file = files[0];
            
            if (!file.type.startsWith('image/')) {
                alert('Please upload an image file (JPEG, PNG).');
                return;
            }

            selectedFile = file;
            
            // Update UI
            fileInfo.textContent = `Selected: ${file.name}`;
            fileInfo.classList.add('selected');
            analyzeBtn.disabled = false;
            
            // Optionally preview original image immediately (omitted to keep flow clean until "Analyze" clicked)
            // But we can reset results
            resultsSection.style.display = 'none';
        }
    }

    // --- API Request ---
    
    analyzeBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        // UI Loading State
        analyzeBtn.disabled = true;
        btnText.style.display = 'none';
        btnLoader.style.display = 'block';
        dropZone.style.pointerEvents = 'none';
        dropZone.style.opacity = '0.7';

        const formData = new FormData();
        formData.append('file', selectedFile);

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.error || 'Server error occurred.');
            }

            const data = await response.json();
            
            // Set Images
            resOriginal.src = data.original;
            resSemantic.src = data.semantic;
            resLanding.src = data.landing;

            // Show Results with Animation Trigger
            resultsSection.style.display = 'block';
            
            // Re-trigger animation by removing and re-adding class (minor hack if needed, but display block is enough usually if keyframes are set)

            setTimeout(() => {
                resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }, 100);

        } catch (error) {
            console.error('Error:', error);
            alert(`Analysis failed: ${error.message}`);
        } finally {
            // Restore UI State
            analyzeBtn.disabled = false;
            btnText.style.display = 'block';
            btnLoader.style.display = 'none';
            dropZone.style.pointerEvents = 'auto';
            dropZone.style.opacity = '1';
        }
    });
});
