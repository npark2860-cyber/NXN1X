// SPDX-License-Identifier: GPL-2.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/maxwell/translate/impl/texture_operand.h"

namespace Shader::Maxwell {

TEST_CASE("Maxwell texture dimension bits retain their instruction encoding", "[video_core]") {
    const auto decode = [](unsigned bits) { return DecodeTextureType(static_cast<TextureDim>(bits)); };
    CHECK(decode(0) == TextureType::Color1D);
    CHECK(decode(1) == TextureType::ColorArray1D);
    CHECK(decode(2) == TextureType::Color2D);
    CHECK(decode(3) == TextureType::ColorArray2D);
    CHECK(decode(4) == TextureType::Color3D);
    CHECK_THROWS_AS(decode(5), NotImplementedException);
    CHECK(decode(6) == TextureType::ColorCube);
    CHECK(decode(7) == TextureType::ColorArrayCube);
}

} // namespace Shader::Maxwell
