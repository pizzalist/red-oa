# Convert each PDF to images, OCR each page, and save the combined text as a txt file
# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths
from transformers import AutoModel, AutoTokenizer
import torch
import os

# Library for converting PDFs to images
from pdf2image import convert_from_path
import tempfile
import sys
from io import StringIO

os.environ["CUDA_VISIBLE_DEVICES"] = '0'
model_name = 'deepseek-ai/DeepSeek-OCR'

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, _attn_implementation='flash_attention_2', trust_remote_code=True, use_safetensors=True)
model = model.eval().cuda().to(torch.bfloat16)
prompt = "<image>\n<|grounding|>Convert the document to markdown. "


from pathlib import Path

crops_dir = paths.DRW_CROPS_DIR
drw_dir = paths.DRW_DIR
app_nums = [d.name for d in crops_dir.iterdir() if d.is_dir()]
xml_count = 0
pdf_count = 0
neither_count = 0
pdf_only_apps = []
neither_apps = []

for app_num in app_nums:
    app_dir = drw_dir / app_num
    
    if not app_dir.exists():
        neither_count += 1
        neither_apps.append(app_num)
        continue
    
    has_xml = False
    has_pdf = False
    
    for datetime_dir in app_dir.iterdir():
        if datetime_dir.is_dir():
            # Check for SPEC_v1.xml
            if (datetime_dir / "SPEC_v1.xml").exists():
                has_xml = True
            
            # Check for PDF files (SPEC_v1.pdf or similar)
            pdf_files = list(datetime_dir.glob("SPEC*.pdf")) + list(datetime_dir.glob("spec*.pdf"))
            if pdf_files:
                has_pdf = True
    
    if has_xml:
        xml_count += 1
    elif has_pdf:
        pdf_count += 1
        pdf_only_apps.append(app_num)
    else:
        neither_count += 1
        neither_apps.append(app_num)



# Create the output directory for OCR results
ocr_output_dir = paths.OCR_DIR
ocr_output_dir.mkdir(exist_ok=True)

for app_num in pdf_only_apps:
    # Skip files that were already processed
    output_file = ocr_output_dir / f"{app_num}_ocr.txt"
    if output_file.exists():
        print(f"Skipping {app_num} (already processed)")
        continue
    
    print(f"Processing {app_num}...")
    
    # Find the directory for this app_num
    app_dir = drw_dir / app_num
    
    if not app_dir.exists():
        print(f"  Warning: {app_num} directory not found")
        continue
    
    # Find the datetime directories (use the first one)
    datetime_dirs = [d for d in app_dir.iterdir() if d.is_dir()]
    if not datetime_dirs:
        print(f"  Warning: No datetime directory found in {app_num}")
        continue
    
    datetime_dir = datetime_dirs[0]  # use the first datetime directory
    
    # Look for the SPEC_v1.pdf file
    pdf_path = datetime_dir / "SPEC_v1.pdf"
    if not pdf_path.exists():
        # Case-insensitive fallback search
        pdf_files = list(datetime_dir.glob("SPEC*.pdf")) + list(datetime_dir.glob("spec*.pdf"))
        if not pdf_files:
            print(f"  Warning: No PDF file found in {app_num}")
            continue
        pdf_path = pdf_files[0]
    
    print(f"  Found PDF: {pdf_path}")
    
    # Convert the PDF to images
    try:
        images = convert_from_path(pdf_path, dpi=300)
        print(f"  Converted to {len(images)} images")
    except Exception as e:
        print(f"  Error converting PDF to images: {e}")
        continue
    
    # Run OCR on each page
    ocr_results = []
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        for page_num, image in enumerate(images, start=1):
            print(f"  Processing page {page_num}/{len(images)}...")
            
            # Save the image to a temporary file
            temp_image_path = temp_path / f"page_{page_num}.jpg"
            image.save(temp_image_path, 'JPEG')
            
            try:
                # Set up stdout capture
                old_stdout = sys.stdout
                sys.stdout = captured_output = StringIO()
                
                # save_results=True writes the result to a file
                res = model.infer(
                    tokenizer, 
                    prompt=prompt, 
                    image_file=str(temp_image_path),
                    output_path=str(temp_path),
                    base_size=1280, 
                    image_size=1280, 
                    crop_mode=False, 
                    save_results=True,
                    test_compress=True
                )
                
                # Restore stdout
                sys.stdout = old_stdout

                # Extract only the actual OCR text from the captured output
                captured_text = captured_output.getvalue()
                
                # Read the saved markdown file
                markdown_file = temp_path / f"{temp_image_path.stem}.md"
                if markdown_file.exists():
                    with open(markdown_file, 'r', encoding='utf-8') as f:
                        text = f.read()
                    ocr_results.append(text)
                elif captured_text.strip():
                    # Strip unnecessary log output from the captured text
                    # Remove lines starting with "===" and other metadata
                    lines = captured_text.split('\n')
                    clean_lines = []
                    for line in lines:
                        # Filter out log lines
                        if line.startswith('===') or \
                           'image size:' in line or \
                           'valid image tokens:' in line or \
                           'output texts tokens' in line or \
                           'compression ratio:' in line or \
                           'BASE:' in line or \
                           'NO PATCHES' in line:
                            continue
                        clean_lines.append(line)
                    
                    clean_text = '\n'.join(clean_lines).strip()
                    if clean_text:
                        ocr_results.append(clean_text)
                    
            except Exception as e:
                # Restore stdout (on error)
                sys.stdout = old_stdout
                print(f"    Error during OCR on page {page_num}: {e}")
    
    # Save the full OCR result to a text file (no page separators)
    with open(output_file, 'w', encoding='utf-8') as f:
        # Add two blank lines between pages
        f.write('\n\n'.join(ocr_results))
    
    print(f"  Saved OCR results to {output_file}")
    print(f"Completed {app_num}\n")
