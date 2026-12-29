from pathlib import Path
from PIL import Image, ImageDraw


def create_icon(destination):
    scale = 4
    image = Image.new('RGBA', (256 * scale, 256 * scale))
    draw = ImageDraw.Draw(image)

    def box(coords):
        return tuple(round(value * scale) for value in coords)

    def line(points, color, width):
        draw.line([tuple(round(value * scale) for value in point) for point in points], fill=color, width=width * scale, joint='curve')

    draw.rounded_rectangle(box((8, 8, 248, 248)), radius=48 * scale, fill='#102B46')
    draw.polygon([box(point) for point in [(51, 53), (177, 37), (211, 191), (70, 211)]], fill='#255572')
    draw.rounded_rectangle(box((76, 49, 184, 207)), radius=12 * scale, fill='#F8FCFF')
    draw.polygon([box(point) for point in [(156, 49), (184, 77), (156, 77)]], fill='#BBDCE5')
    for ypos, right in [(98, 159), (119, 159), (140, 159), (161, 142)]:
        draw.rounded_rectangle(box((94, ypos, right, ypos + 7)), radius=3 * scale, fill='#446779')
    for corner in [(48, 48, 1, 1), (208, 48, -1, 1), (48, 208, 1, -1), (208, 208, -1, -1)]:
        x, y, dx, dy = corner
        line([(x + 26 * dx, y), (x, y), (x, y + 26 * dy)], '#38D9B1', 9)
    draw.rounded_rectangle(box((164, 164, 222, 222)), radius=18 * scale, fill='#15AD93', outline='#102B46', width=4 * scale)
    line([(178, 193), (189, 204), (208, 182)], '#FFFFFF', 8)
    png = image.resize((256, 256), Image.Resampling.LANCZOS)
    png.save(destination / 'YADAK.png')
    png.save(destination / 'YADAK.ico', sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


if __name__ == '__main__':
    import sys
    create_icon(Path(sys.argv[1]))
