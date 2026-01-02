"""
Web UI for Groq RAG System - Fixed Version
Run with: python web_app.py
"""

import os
import json
from pathlib import Path
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

from app import RAGApplication
from utils import setup_logger

logger = setup_logger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = Path('./sample_data')
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
ALLOWED_EXTENSIONS = {'txt', 'md', 'pdf', 'docx', 'ppt', 'pptx', 'png', 'jpg', 'jpeg', 'bmp', 'gif', 'webp'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size

# Initialize RAG system
print("\n" + "="*60)
print("Initializing RAG System...")
print("="*60)

rag = RAGApplication(
    data_dir=str(UPLOAD_FOLDER),
    index_dir=os.getenv("INDEX_DIR", "./index")
)

# Index documents on startup
print("\nScanning for documents...")
initial_stats = rag.ingest_documents()
print(f"\nSystem Ready!")
print(f"Indexed: {initial_stats.get('total_chunks', 0)} chunks")
print(f"Files: {initial_stats.get('processed_files', 0)} processed")
print("="*60 + "\n")


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Serve the main page"""
    return render_template('template.html')


@app.route('/upload', methods=['POST'])
def upload_files():
    """Handle file uploads and trigger reindexing"""
    try:
        if 'files' not in request.files:
            return jsonify({"success": False, "error": "No files provided"}), 400
        
        files = request.files.getlist('files')
        
        if not files:
            return jsonify({"success": False, "error": "No files selected"}), 400
        
        uploaded_count = 0
        errors = []
        
        # Save uploaded files
        for file in files:
            if file and file.filename:
                if allowed_file(file.filename):
                    filename = secure_filename(file.filename)
                    file_path = UPLOAD_FOLDER / filename
                    
                    try:
                        file.save(str(file_path))
                        uploaded_count += 1
                        logger.info(f"Uploaded: {filename}")
                    except Exception as e:
                        errors.append(f"{filename}: {str(e)}")
                        logger.error(f"Failed to save {filename}: {str(e)}")
                else:
                    errors.append(f"{file.filename}: Invalid file type")
        
        # Automatically reindex after upload
        if uploaded_count > 0:
            logger.info(f"Reindexing with {uploaded_count} new file(s)...")
            reindex_stats = rag.ingest_documents(force_reindex=True)
            
            return jsonify({
                "success": True,
                "uploaded": uploaded_count,
                "errors": errors,
                "reindexed": True,
                "stats": {
                    "total_chunks": reindex_stats.get('total_chunks', 0),
                    "processed_files": reindex_stats.get('processed_files', 0)
                }
            })
        else:
            return jsonify({
                "success": False,
                "error": "No files were uploaded successfully",
                "errors": errors
            }), 400
        
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/reindex', methods=['POST'])
def reindex():
    """Manually reindex documents"""
    try:
        logger.info("Manual reindex triggered...")
        stats = rag.ingest_documents(force_reindex=True)
        logger.info(f"Reindex complete: {stats.get('total_chunks', 0)} chunks")
        
        return jsonify({
            "success": True,
            "stats": stats
        })
    except Exception as e:
        logger.error(f"Reindex error: {str(e)}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/generate', methods=['POST'])
def generate():
    """Generate test cases endpoint - FIXED VERSION"""
    try:
        data = request.json
        query = data.get('query', '')
        top_k = data.get('top_k', 5)
        
        if not query:
            return jsonify({"error": "Query is required"}), 400
        
        # Check if system is indexed
        if not rag.indexed or len(rag.vector_store.chunks) == 0:
            return jsonify({
                "error": "No documents indexed. Please upload documents first.",
                "suggestion": "Click 'Upload Files' to add documents before generating test cases.",
                "test_cases": []
            }), 400
        
        logger.info(f"Query: {query}")
        logger.info(f"Searching in {len(rag.vector_store.chunks)} chunks...")
        
        # Process query with uploaded documents
        result = rag.query(
            query_text=query,
            top_k=top_k,
            min_confidence=0.25,
            debug=False
        )
        
        # Log generation results
        if result.get('test_cases'):
            logger.info(f"Generated {len(result['test_cases'])} test cases")
        else:
            logger.warning("No test cases generated")
        
        # Ensure we always return proper structure
        if 'test_cases' not in result:
            result['test_cases'] = []
        
        if 'metadata' not in result:
            result['metadata'] = {
                "chunks_retrieved": 0,
                "avg_confidence": 0,
                "model": "groq"
            }
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Generate error: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            "error": f"Failed to generate test cases: {str(e)}",
            "suggestion": "Please try again or check your documents.",
            "test_cases": [],
            "metadata": {
                "chunks_retrieved": 0,
                "avg_confidence": 0,
                "model": "groq"
            }
        }), 500


@app.route('/status')
def status():
    """System status endpoint"""
    try:
        # Get all files in upload folder
        all_files = []
        for ext in ALLOWED_EXTENSIONS:
            all_files.extend(list(UPLOAD_FOLDER.rglob(f'*.{ext}')))
        
        file_count = len([f for f in all_files if f.is_file()])
        
        return jsonify({
            "status": "running",
            "indexed": rag.indexed,
            "total_chunks": len(rag.vector_store.chunks) if rag.indexed else 0,
            "total_files": file_count,
            "model": "llama-3.3-70b-versatile",
            "upload_folder": str(UPLOAD_FOLDER)
        })
    except Exception as e:
        logger.error(f"Status error: {str(e)}")
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route('/files')
def list_files():
    """List all uploaded files"""
    try:
        files = []
        
        # Scan for all supported file types
        for ext in ALLOWED_EXTENSIONS:
            for file_path in UPLOAD_FOLDER.rglob(f'*.{ext}'):
                if file_path.is_file():
                    files.append({
                        "name": file_path.name,
                        "size": file_path.stat().st_size,
                        "size_formatted": format_file_size(file_path.stat().st_size),
                        "modified": file_path.stat().st_mtime,
                        "extension": file_path.suffix.lower()
                    })
        
        # Sort by name
        files.sort(key=lambda x: x['name'])
        
        return jsonify({"files": files, "count": len(files)})
        
    except Exception as e:
        logger.error(f"List files error: {str(e)}")
        return jsonify({"error": str(e), "files": [], "count": 0}), 500


def format_file_size(size_bytes):
    """Format file size in human-readable format"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    
    print("\n" + "="*60)
    print("RAG Test Case Generator - Web Interface")
    print("="*60)
    print(f"\nOpen your browser:")
    print(f"   http://localhost:{port}")
    print(f"\nFeatures:")
    print(f"   - Upload documents (PDF, DOCX, TXT, MD, Images)")
    print(f"   - AI-powered test case generation")
    print(f"   - Hybrid search (Vector + BM25)")
    print(f"   - Auto-reindexing on upload")
    print(f"\nUpload folder: {UPLOAD_FOLDER.absolute()}")
    print(f"Current index: {initial_stats.get('total_chunks', 0)} chunks from {initial_stats.get('processed_files', 0)} files")
    print(f"\nPress Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=port, debug=False)