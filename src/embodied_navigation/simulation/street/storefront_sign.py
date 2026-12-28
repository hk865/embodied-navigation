"""用可复核的字体排印虚构门牌，作为原有雨篷表面上的实体纹理参与透视与遮挡。"""

from embodied_navigation.common.runtime_io import sha256_file


_COLORS = {
    "harbor": ("#183d4b", "#f8eacc", "#e0a859"), "cafe": ("#793827", "#ffefda", "#ffd178"),
    "market": ("#184535", "#fff9e7", "#a4ce85"), "deli": ("#fbde81", "#552317", "#9b3826"),
    "clinic": ("#145076", "#f5fff9", "#83dcd2"), "tea": ("#422941", "#ffeff9", "#e59893"),
}


def _shop_text(folder, spec, index):
    """以实体长宽比排版。门牌号与店名分列，保留四边留白，所有图案随建筑接受原生光照。"""
    from PIL import Image, ImageDraw, ImageFont

    w, h = spec["size_m"]
    texture = folder / f"lettering_{index:02d}.png"
    width, height = round(256 * w / h), 256
    bg, ink, trim = _COLORS[spec["palette"]]
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width - 1, 8), fill=trim)
    draw.rectangle((0, height - 9, width - 1, height - 1), fill=trim)
    boundary = width - 300
    draw.line((boundary, 49, boundary, height - 49), fill=trim, width=5)
    number = ImageFont.truetype("DejaVuSans-Bold.ttf", 150)
    draw.text((boundary + 150, 118), spec["number"], font=number, anchor="mm", fill=ink)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 174)
    length = font.getlength(spec["name"])
    if length > boundary - 90:
        font = font.font_variant(size=int(font.size * (boundary - 90) / length))
    draw.text((boundary // 2, 118), spec["name"], font=font, anchor="mm", fill=ink)
    image.save(texture)
    return texture


def _pharmacy_text(folder, spec):
    from PIL import Image, ImageDraw, ImageFont

    texture = folder / "fascia.png"
    image = Image.new("RGB", (3072, 256), "#053b40")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 166)
    draw.rectangle((0, 0, 253, 255), fill="#1cb692")
    draw.rectangle((47, 103, 206, 153), fill="white")
    draw.rectangle((101, 49, 152, 207), fill="white")
    draw.text((1494, 129), spec["name"], font=font, anchor="mm", fill="white")
    draw.line((2732, 44, 2732, 212), fill="#4ab5a4", width=5)
    draw.text((2896, 128), spec["number"], font=font, anchor="mm", fill="#f9e9be")
    image.save(texture)
    return texture


def install_sign(stage, folder, spec, index=None):
    from pxr import Gf, Sdf, UsdGeom

    # 保留原有药房单店输出。新街区的每个店面有独立画布、实体尺寸和朝向。
    texture = _pharmacy_text(folder, spec) if index is None else _shop_text(folder, spec, index)
    root = "/Storefront" if index is None else f"/Storefront/Unit{index:02d}"
    w, h = spec.get("size_m", [6., .5])
    a, b = w * spec.get("normal_y", 1) / 2., h / 2.
    x, y, z = spec["xyz_m"]
    mesh = UsdGeom.Mesh.Define(stage, root + "/Lettering")
    mesh.CreatePointsAttr([Gf.Vec3f(x + dx, y, z + dz) for dx, dz in
                           [(a, -b), (-a, -b), (-a, b), (a, b)]])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    bind_texture(stage, [mesh.GetPrim()], root, texture)
    return dict(texture=texture.name, sha256=sha256_file(texture), font="DejaVu Sans Bold",
                text=spec["name"], number=spec["number"],
                carrier=spec.get("carrier", "Object_0_building"), gap_m=0.010)


def bind_texture(stage, targets, root, texture):
    """以相同的原色纹理与粗糙度绑定实体店招和原生广告面组。"""
    from pxr import Sdf, UsdShade

    material = UsdShade.Material.Define(stage, root + "/Paint")

    def shader(name, shader_type):
        part = UsdShade.Shader.Define(stage, root + "/Paint/" + name)
        part.CreateIdAttr(shader_type)
        return part

    t = Sdf.ValueTypeNames
    reader = shader("Coordinates", "UsdPrimvarReader_float2")
    reader.CreateInput("varname", t.String).Set("st")
    tex = shader("Lettering", "UsdUVTexture")
    tex.CreateInput("file", t.Asset).Set(Sdf.AssetPath(str(texture)))
    tex.CreateInput("sourceColorSpace", t.Token).Set("sRGB")
    tex.CreateInput("st", t.Float2).ConnectToSource(reader.CreateOutput("result", t.Float2))
    surface = shader("Ink", "UsdPreviewSurface")
    surface.CreateInput("roughness", t.Float).Set(0.64)
    surface.CreateInput("diffuseColor", t.Color3f).ConnectToSource(tex.CreateOutput("rgb", t.Float3))
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", t.Token))
    for prim in targets:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
