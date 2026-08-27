import gradio as gr
import cv2
import numpy as np
import os
import tempfile
import zipfile

def extract_clean_logo(logo_path):
    logo = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
    if logo is None: return None
    
    if len(logo.shape) == 3 and logo.shape[2] == 4:
        logo_rgba = logo
    else:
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

    pts = cv2.findNonZero(logo_rgba[:, :, 3])
    if pts is None:
        return logo_rgba
    x, y, w, h = cv2.boundingRect(pts)
    return logo_rgba[y:y+h, x:x+w]

def process_single(img_path, cropped_logo):
    img = cv2.imread(img_path)
    if img is None: return None
    
    h_o, w_o = img.shape[:2]
    
    roi_y = int(h_o * 0.35)
    roi_x = int(w_o * 0.35)
    roi_hsv = cv2.cvtColor(img[roi_y:, roi_x:], cv2.COLOR_BGR2HSV)
    
    m_g = cv2.inRange(roi_hsv, (30, 35, 35), (90, 255, 255))
    m_o = cv2.inRange(roi_hsv, (3, 50, 50), (28, 255, 255))
    m_txt = cv2.inRange(roi_hsv, (28, 15, 15), (95, 255, 185))
    mask_old = cv2.bitwise_or(m_g, m_o)
    mask_old = cv2.bitwise_or(mask_old, m_txt)
    
    out = img.copy()
    pts_old = cv2.findNonZero(mask_old)
    
    wn, hn = cropped_logo.shape[1], cropped_logo.shape[0]
    
    # Se encontrou logo antiga, cola por cima da bounding box
    if pts_old is not None and len(pts_old) > 30:
        xo, yo, wo, ho = cv2.boundingRect(pts_old)
        
        pad_x = int(wo * 0.05)
        pad_y = int(ho * 0.05)
        target_w = wo + pad_x * 2
        target_h = ho + pad_y * 2
        
        pos_x = (xo + roi_x) - pad_x
        pos_y = (yo + roi_y) - pad_y
        
        pos_x = max(0, pos_x)
        pos_y = max(0, pos_y)
        end_x = min(w_o, pos_x + target_w)
        end_y = min(h_o, pos_y + target_h)
        target_w = end_x - pos_x
        target_h = end_y - pos_y
        
        if target_w > 0 and target_h > 0:
            resized_logo = cv2.resize(cropped_logo, (target_w, target_h), interpolation=cv2.INTER_AREA)
            alpha_overlay = resized_logo[:, :, 3] / 255.0
            
            for c in range(3):
                out[pos_y:pos_y+target_h, pos_x:pos_x+target_w, c] = (
                    resized_logo[:, :, c] * alpha_overlay + 
                    out[pos_y:pos_y+target_h, pos_x:pos_x+target_w, c] * (1.0 - alpha_overlay)
                ).astype(np.uint8)
    else:
        # Sem logo antiga, estampa padrao
        target_w = int(w_o * 0.45)
        target_h = int(target_w / (wn/hn))
        resized_logo = cv2.resize(cropped_logo, (target_w, target_h), interpolation=cv2.INTER_AREA)
        pad = int(w_o * 0.03)
        pos_x = max(0, w_o - target_w - pad)
        pos_y = max(0, h_o - target_h - pad)
        
        alpha_overlay = resized_logo[:, :, 3] / 255.0
        for c in range(3):
            out[pos_y:pos_y+target_h, pos_x:pos_x+target_w, c] = (
                resized_logo[:, :, c] * alpha_overlay + 
                out[pos_y:pos_y+target_h, pos_x:pos_x+target_w, c] * (1.0 - alpha_overlay)
            ).astype(np.uint8)
            
    return out

def process_images(logo_path, product_paths):
    if not logo_path or not product_paths:
        return None
    
    cropped_logo = extract_clean_logo(logo_path)
    if cropped_logo is None:
        raise Exception("Erro ao processar a nova logo.")
    
    temp_dir = tempfile.mkdtemp()
    processed_files = []
    
    for path in product_paths:
        result = process_single(path, cropped_logo)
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

with gr.Blocks(title="Substituidor de Logo (V11 Sticker Method)") as demo:
    gr.Markdown("# Substituidor de Logo - V11 Sticker (Zero Distorções)")
    gr.Markdown("✅ **100% Livre de Borrões:** Não utiliza inpainting. As bordas dos vidros e metais ficam perfeitamente intactas.\n✅ **Sobreposição Exata:** Detecta a caixa exata da logo antiga e 'cola' a nova logo por cima como um adesivo na mesma proporção.")
    
    with gr.Row():
        with gr.Column():
            logo_in = gr.Image(type="filepath", label="Nova Logo")
        with gr.Column():
            products_in = gr.File(file_count="multiple", label="Imagens dos Produtos")
            
    btn = gr.Button("Processar Imagens", variant="primary")
    output = gr.File(label="Baixar Imagens Prontas (ZIP)")
    
    btn.click(fn=process_images, inputs=[logo_in, products_in], outputs=output)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7873)
