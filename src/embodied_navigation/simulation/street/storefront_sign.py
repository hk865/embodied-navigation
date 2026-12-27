"""用可复核的字体排印虚构门牌，作为原有雨篷表面上的实体纹理参与透视与遮挡。"""

from embodied_navigation.common.runtime_io import sha256_file


def install_sign(stage, folder, spec):
    from PIL import Image, ImageDraw, ImageFont
    from pxr import Gf, Sdf, UsdGeom, UsdShade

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
    x, y, z = spec["xyz_m"]
    mesh = UsdGeom.Mesh.Define(stage, "/Storefront/Lettering")
    mesh.CreatePointsAttr([Gf.Vec3f(x + a, y, z + b) for a, b in
                           [(3.0, -0.25), (-3.0, -0.25), (-3.0, 0.25), (3.0, 0.25)]])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    material = UsdShade.Material.Define(stage, "/Storefront/Paint")

    def shader(name, shader_type):
        part = UsdShade.Shader.Define(stage, "/Storefront/Paint/" + name)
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
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return dict(texture=texture.name, sha256=sha256_file(texture), font="DejaVu Sans Bold",
                text=spec["name"], number=spec["number"], carrier="Object_0_building", gap_m=0.010)
