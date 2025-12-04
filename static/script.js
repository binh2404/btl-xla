// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const previewSection = document.getElementById('previewSection');
const originalImage = document.getElementById('originalImage');
const enhancedImage = document.getElementById('enhancedImage');
const originalInfo = document.getElementById('originalInfo');
const enhancedInfo = document.getElementById('enhancedInfo');
const loading = document.getElementById('loading');
const enhanceBtn = document.getElementById('enhanceBtn');
const downloadBtn = document.getElementById('downloadBtn');
const resetBtn = document.getElementById('resetBtn');

let currentFile = null;
let downloadUrl = null;

// Event Listeners
uploadArea.addEventListener('click', () => fileInput.click());
uploadArea.addEventListener('dragover', handleDragOver);
uploadArea.addEventListener('dragleave', handleDragLeave);
uploadArea.addEventListener('drop', handleDrop);
fileInput.addEventListener('change', handleFileSelect);
enhanceBtn.addEventListener('click', handleEnhance);
downloadBtn.addEventListener('click', handleDownload);
resetBtn.addEventListener('click', handleReset);

// Drag and Drop Handlers
function handleDragOver(e) {
    e.preventDefault();
    uploadArea.classList.add('dragover');
}

function handleDragLeave(e) {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
}

function handleDrop(e) {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        processFile(files[0]);
    }
}

function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        processFile(file);
    }
}

function processFile(file) {
    // Validate file type
    if (!file.type.startsWith('image/')) {
        alert('Vui lòng chọn file ảnh!');
        return;
    }

    // Validate file size (10MB)
    if (file.size > 10 * 1024 * 1024) {
        alert('File quá lớn! Vui lòng chọn file nhỏ hơn 10MB.');
        return;
    }

    currentFile = file;

    // Display original image
    const reader = new FileReader();
    reader.onload = (e) => {
        originalImage.src = e.target.result;
        originalImage.style.display = 'block';
        
        // Get image dimensions
        const img = new Image();
        img.onload = () => {
            originalInfo.textContent = `Kích thước: ${img.width} x ${img.height}px | Dung lượng: ${formatFileSize(file.size)}`;
        };
        img.src = e.target.result;
    };
    reader.readAsDataURL(file);

    // Show preview section
    previewSection.style.display = 'block';
    uploadArea.style.display = 'none';
    
    // Reset enhanced image
    enhancedImage.style.display = 'none';
    loading.style.display = 'none';
    downloadBtn.style.display = 'none';
    downloadUrl = null;
}

async function handleEnhance() {
    if (!currentFile) {
        alert('Vui lòng chọn ảnh trước!');
        return;
    }

    // Show loading
    loading.style.display = 'flex';
    enhancedImage.style.display = 'none';
    enhanceBtn.disabled = true;
    enhanceBtn.textContent = 'Đang xử lý...';

    try {
        const formData = new FormData();
        formData.append('file', currentFile);
        formData.append('scale', '2');

        const response = await fetch('/api/enhance', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Lỗi khi xử lý ảnh');
        }

        const result = await response.json();
        
        if (result.success) {
            // Display enhanced image
            downloadUrl = result.download_url;
            enhancedImage.src = downloadUrl;
            enhancedImage.style.display = 'block';
            loading.style.display = 'none';
            
            // Update info
            enhancedInfo.textContent = `Kích thước: ${result.enhanced_size}px`;
            
            // Show download button
            downloadBtn.style.display = 'block';
            
            // Get actual image dimensions
            const img = new Image();
            img.onload = () => {
                enhancedInfo.textContent = `Kích thước: ${img.width} x ${img.height}px`;
            };
            img.src = downloadUrl;
        } else {
            throw new Error(result.message || 'Lỗi không xác định');
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Lỗi: ' + error.message);
        loading.style.display = 'none';
    } finally {
        enhanceBtn.disabled = false;
        enhanceBtn.textContent = 'Nâng Cao Ảnh';
    }
}

function handleDownload() {
    if (downloadUrl) {
        window.open(downloadUrl, '_blank');
    }
}

function handleReset() {
    currentFile = null;
    downloadUrl = null;
    fileInput.value = '';
    previewSection.style.display = 'none';
    uploadArea.style.display = 'block';
    enhancedImage.style.display = 'none';
    loading.style.display = 'none';
    downloadBtn.style.display = 'none';
}

function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

// Check API health on load
window.addEventListener('load', async () => {
    try {
        const response = await fetch('/health');
        const data = await response.json();
        console.log('API Status:', data);
    } catch (error) {
        console.error('API không khả dụng:', error);
    }
});

