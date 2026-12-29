"""Generate a planar document with a known pinhole camera transform."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def generate(output):
    output.mkdir(parents=True, exist_ok=True)
    width, height = 1000, 1400
    page = np.full((height, width, 3), 255, np.uint8)
    columns = [80, 500, 920]
    rows = list(range(240, 1241, 125))
    cv2.putText(page, "DOCUMENT GEOMETRY TEST", (80, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
    for row in rows:
        cv2.line(page, (columns[0], row), (columns[-1], row), (0, 0, 0), 4)
    for column in columns:
        cv2.line(page, (column, rows[0]), (column, rows[-1]), (0, 0, 0), 4)
    for index in range(len(rows)-1):
        for column, label in zip(columns, ("Document record", "Verified entry")):
            cv2.putText(page, label, (column+20, rows[index]+76), cv2.FONT_HERSHEY_SIMPLEX, .95, (0, 0, 0), 2, cv2.LINE_AA)
    canvas_width, canvas_height = 1500, 1700
    focal = 1450.0
    camera = np.array([[focal, 0, canvas_width/2], [0, focal, canvas_height/2], [0, 0, 1.]])
    rotation, _ = cv2.Rodrigues(np.array([.28, -.31, .065], dtype=float))
    translation = np.array([0., 0., 1850.])
    centered = np.array([[1., 0, -width/2], [0, 1., -height/2], [0, 0, 1.]])
    transform = camera @ np.column_stack((rotation[:, :2], translation)) @ centered
    transform /= transform[2, 2]
    warped = cv2.warpPerspective(page, transform, (canvas_width, canvas_height), borderValue=(54, 54, 54))
    cv2.imwrite(str(output / "clean.png"), page)
    cv2.imwrite(str(output / "perspective.png"), warped)
    metadata = {"seed": 42, "H_true": transform.tolist(), "camera_matrix": camera.tolist(),
                "aspect_ratio_true": (width-1)/(height-1), "page_size": [width,height],
                "canvas_size": [canvas_width,canvas_height], "expected_word_count_min": 32,
                "reference_corners": [[0,0],[width-1,0],[width-1,height-1],[0,height-1]],
                "table_reference_x": columns, "table_reference_y": rows}
    (output / "ground_truth.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
