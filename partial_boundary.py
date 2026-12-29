"""Visible paper silhouette, including incomplete boundaries at the frame."""
import cv2
import numpy as np


def visible_paper(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    threshold, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    kernel_size = max(3, min(15, (min(height,width)//40)|1))
    binary = cv2.morphologyEx(binary,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kernel_size,kernel_size)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count < 2:
        return None, {"status": "NO_VISIBLE_REGION", "threshold": float(threshold)}
    index = 1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    region = np.uint8(labels == index)*255
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(region)
    cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    fraction = float(np.count_nonzero(mask)/mask.size)
    contacts = {"left": float(np.mean(mask[:,0] > 0)), "right": float(np.mean(mask[:,-1] > 0)),
                "top": float(np.mean(mask[0] > 0)), "bottom": float(np.mean(mask[-1] > 0))}
    contrast = float(np.median(gray[mask > 0])-np.median(gray[mask == 0])) if np.any(mask==0) else 0.
    report = {"area_fraction": fraction, "otsu_threshold": float(threshold), "inside_outside_median_difference": contrast,
              "frame_contact_fraction": contacts, "frame_contact_threshold": .05,
              "visible_region_valid": fraction >= .2 and contrast >= 20,
              "physical_four_corners_verified": False,
              "status": "PARTIAL_VISIBLE_BOUNDARY" if max(contacts.values()) > .05 else "VISIBLE_REGION_CANDIDATE"}
    return mask if report["visible_region_valid"] else None, report
