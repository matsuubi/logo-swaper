import gradio as gr
import cv2
import numpy as np
import os
import tempfile
import zipfile

def standardize_logo_alpha_perfect(logo_path):
    logo = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
    if logo is None: return None
    logo_float = logo.astype(np.float32)
    diff = 255.0 - logo_float
    max_diff = np.max(diff, axis=2)
    alpha_f = np.clip((max_diff - 15.0) / 45.0, 0.0, 1.0)
    logo_unpre = np.zeros_like(logo_float)
    for c in range(3):
        mask = alpha_f > 0.01
        logo_unpre[mask, c] = (logo_float[mask, c] - 255.0 * (1.0 - alpha_f[mask])) / alpha_f[mask]
        logo_unpre[~mask, c] = 255.0
    logo_unpre = np.clip(logo_unpre, 0, 255).astype(np.uint8)
    logo_rgba = cv2.cvtColor(logo_unpre, cv2.COLOR_BGR2BGRA)
    logo_rgba[:, :, 3] = (alpha_f * 255).astype(np.uint8)
    
    coords = cv2.findNonZero(logo_rgba[:, :, 3])
    if coords is None:
        return logo_rgba
    x, y, w, h = cv2.boundingRect(coords)
    cropped_logo = logo_rgba[y:y+h, x:x+w]
    max_dim = 130
    scale = max_dim / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized_logo = cv2.resize(cropped_logo, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((256, 256, 4), dtype=np.uint8)
    margin = 15
    start_y = 256 - margin - new_h
    start_x = 256 - margin - new_w
    
    start_y = max(0, start_y)
    start_x = max(0, start_x)
    end_y = min(256, start_y + new_h)
    end_x = min(256, start_x + new_w)
    
    canvas[start_y:end_y, start_x:end_x] = resized_logo[:end_y-start_y, :end_x-start_x]
    return canvas

def get_safe_old_logo_mask_tight(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([85, 255, 255])
    lower_orange = np.array([5, 100, 100])
    upper_orange = np.array([25, 255, 255])
    
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    mask_orange = cv2.inRange(hsv, lower_orange, upper_orange)
    
    h, w = img.shape[:2]
    mask_green[:int(h*0.3), :] = 0
    mask_green[:, :int(w*0.3)] = 0
    mask_orange[:int(h*0.3), :] = 0
    mask_orange[:, :int(w*0.3)] = 0
    
    kernel_prox = np.ones((80, 80), np.uint8)
    dilated_orange = cv2.dilate(mask_orange, kernel_prox)
    true_green = cv2.bitwise_and(mask_green, dilated_orange)
    
    dilated_green = cv2.dilate(true_green, kernel_prox)
    true_orange = cv2.bitwise_and(mask_orange, dilated_green)
    
    full_mask = cv2.bitwise_or(true_green, true_orange)
    coords_logo = cv2.findNonZero(full_mask)
    
    if coords_logo is None:
        return np.zeros(img.shape[:2], dtype=np.uint8)
        
    gx, gy, gw, gh = cv2.boundingRect(coords_logo)
    
    kernel = np.ones((9, 9), np.uint8)
    mask_tight = cv2.dilate(full_mask, kernel, iterations=2)
    
    ty1 = gy + gh
    ty2 = min(img.shape[0], ty1 + 30)
    tx1 = max(0, gx - 10)
    tx2 = min(img.shape[1], gx + gw + 10)
    
    if ty1 < img.shape[0]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, dark_mask = cv2.threshold(gray[ty1:ty2, tx1:tx2], 200, 255, cv2.THRESH_BINARY_INV)
        
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dark_mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 80: 
                mask_tight[ty1:ty2, tx1:tx2][labels == i] = 255

    return cv2.dilate(mask_tight, np.ones((5,5), np.uint8))

def process_single(img_path, logo_rgba):
    img = cv2.imread(img_path)
    if img is None: return None
    
    if img.shape[:2] != (256, 256):
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        
    mask = get_safe_old_logo_mask_tight(img)
    if np.count_nonzero(mask) > 10:
        inpainted = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
    else:
        inpainted = img.copy()
        
    alpha = logo_rgba[:, :, 3] / 255.0
    for c in range(3):
        inpainted[:,:,c] = (logo_rgba[:,:,c] * alpha + inpainted[:,:,c] * (1 - alpha)).astype(np.uint8)
        
    return inpainted

def process_images(logo_path, product_paths):
    if not logo_path or not product_paths:
        return None
    
    logo_rgba = standardize_logo_alpha_perfect(logo_path)
    if logo_rgba is None:
        raise Exception("Erro ao processar a nova logo.")
    
    temp_dir = tempfile.mkdtemp()
    processed_files = []
    
    for path in product_paths:
        result = process_single(path, logo_rgba)
        if result is None: continue
        
        filename = os.path.basename(path)
        name, _ = os.path.splitext(filename)
        save_path = os.path.join(temp_dir, f"{name}_pronta.png")
        cv2.imwrite(save_path, result)
        processed_files.append(save_path)
        
    if not processed_files:
        raise Exception("Nenhuma imagem processada.")
        
    zip_path = os.path.join(temp_dir, "imagens_processadas.zip")
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for f in processed_files:
            zipf.write(f, os.path.basename(f))
    return zip_path

with gr.Blocks(title="Substituidor de Logo (Versão Clássica V14)") as demo:
    gr.Markdown("# Substituidor de Logo - Versão Clássica")
    gr.Markdown("✅ **Retorno à Versão 'Quase Perfeita':** Restaurei o algoritmo exato que apagava a logo perfeitamente com inpainting suave.\n✅ **Zero Pontinhos Brancos:** Mantive apenas a correção que remove 100% dos pontinhos brancos da nova logo.")
    
    with gr.Row():
        with gr.Column():
            logo_in = gr.Image(type="filepath", label="Nova Logo")
        with gr.Column():
            products_in = gr.File(file_count="multiple", label="Imagens dos Produtos")
            
    btn = gr.Button("Processar Imagens", variant="primary")
    output = gr.File(label="Baixar Imagens Prontas (ZIP)")
    
    btn.click(fn=process_images, inputs=[logo_in, products_in], outputs=output)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7874)
