from PIL import Image
import cv2
import numpy as np
import os

def split_image_elements_tolerant(image_path, output_dir, background_color_hex="#E13BFD", tolerance=30):
    """
    指定された背景色に近い色を許容範囲（tolerance）を設けて透過し、
    各要素を個別のPNGファイルとして保存します。

    Args:
        image_path (str): 入力画像のパス。
        output_dir (str): 分割した画像を保存するディレクトリ。
        background_color_hex (str): 背景色の16進数カラーコード。
        tolerance (int): 色の許容範囲。0から255の値をとり、大きいほど多くの色が背景とみなされる。
    """
    # 出力ディレクトリが存在しない場合は作成
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    try:
        img_pil = Image.open(image_path).convert("RGBA")
    except FileNotFoundError:
        print(f"エラー: ファイルが見つかりません: {image_path}")
        return
        
    # PillowイメージをNumPy配列に変換
    img_np = np.array(img_pil)

    # 16進数カラーコードをRGBに変換
    hex_color = background_color_hex.lstrip('#')
    bg_color = np.array([int(hex_color[i:i+2], 16) for i in (0, 2, 4)])

    # --- ここが改善点 ---
    # 画像のRGBチャンネルと背景色の差を計算
    # 各ピクセルのRGB値と指定された背景色の差の絶対値を取る
    diff = np.abs(img_np[:, :, :3] - bg_color)
    
    # 3つのチャンネル(R,G,B)の差がすべて許容範囲内にあるピクセルを特定
    mask = np.all(diff <= tolerance, axis=2)

    # 特定したピクセルのアルファチャンネル（透明度）を0（完全に透明）にする
    img_np[mask, 3] = 0
    
    # NumPy配列をPillowイメージに戻す
    img_pil = Image.fromarray(img_np)
    # --- 改善ここまで ---

    # --- ステップ3: 要素の輪郭検出 (OpenCVを使用) ---
    # OpenCVで扱える形式に変換（アルファチャンネルのみが必要）
    alpha = img_np[:, :, 3]

    # 輪郭を見つける
    contours, _ = cv2.findContours(alpha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # --- ステップ4 & 5: 要素の切り出しと保存 ---
    for i, contour in enumerate(contours):
        # 小さすぎる輪郭はノイズの可能性があるので無視する（任意）
        if cv2.contourArea(contour) < 50: # 面積が50ピクセル未満のものは除外
            continue

        x, y, w, h = cv2.boundingRect(contour)
        
        # 元のPillow画像から要素を切り出す
        element = img_pil.crop((x, y, x + w, y + h))
        
        # ファイルとして保存
        output_path = os.path.join(output_dir, f"element_{i+1}.png")
        element.save(output_path, "PNG")
        print(f"要素{i+1}を{output_path}に保存しました。")


# toleranceの値を調整してみてください (例: 20, 30, 50など)
# カレントディレクトリの画像ファイルのみ対応しています
split_image_elements_tolerant('sample.png', 'output_elements', background_color_hex="#E13BFD", tolerance=70)