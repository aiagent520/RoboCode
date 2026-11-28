#!/usr/bin/env python3
"""
make_markers.py - printable ArUco markers for the shelf lip.

    python3 make_markers.py            # -> shelf_markers.pdf (print at 100%)

Prints IDs 0-7 from DICT_4X4_50, each MARKER_SIZE_MM wide, with an ID label
and a cut line. Print on plain paper at "actual size" / 100% scale (NOT
"fit to page"), then measure one black square with a ruler: if it isn't
exactly 30.0 mm, put the measured value into MARKER_SIZE_MM in
book_borders.py.
"""
import cv2
import numpy as np

from book_borders import ARUCO_DICT, MARKER_SIZE_MM

DPI = 300
IDS = [0, 1, 2, 3, 4, 5, 6, 7]
MM = DPI / 25.4

dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
side = int(round(MARKER_SIZE_MM * MM))
quiet = int(round(6 * MM))           # white border: ArUco needs this
cell = side + 2 * quiet
label_h = int(round(8 * MM))

page_w, page_h = int(210 * MM), int(297 * MM)   # A4 (fits US Letter too)
page = np.full((page_h, page_w), 255, np.uint8)
cols = 3
x0, y0 = int(15 * MM), int(15 * MM)
for n, mid in enumerate(IDS):
    r, c = divmod(n, cols)
    x = x0 + c * (cell + int(8 * MM))
    y = y0 + r * (cell + label_h + int(8 * MM))
    m = cv2.aruco.generateImageMarker(dictionary, mid, side)
    page[y + quiet:y + quiet + side, x + quiet:x + quiet + side] = m
    cv2.rectangle(page, (x, y), (x + cell, y + cell + label_h), 180, 2)   # cut line
    cv2.putText(page, f"ID {mid}   {MARKER_SIZE_MM:.0f} mm", (x + quiet, y + cell + label_h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)

# Save as PDF with the DPI embedded so "100% / actual size" prints true scale.
try:
    from PIL import Image
    Image.fromarray(page).save("shelf_markers.pdf", resolution=DPI)
    print("wrote shelf_markers.pdf - print at 100% / actual size")
except ImportError:
    cv2.imwrite("shelf_markers.png", page)
    print("wrote shelf_markers.png - set the print size so each square is 30 mm")
