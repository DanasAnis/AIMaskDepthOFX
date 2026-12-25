#include "AimaskGL.h"

#include <GL/gl.h>
#include <GL/glext.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace aimask {

namespace {

using GlxGetProcFn = void* (*)(const unsigned char*);
using EglGetProcFn = void* (*)(const char*);

// Minimal Khronos EGL 1.5 ABI definitions (zero libegl-dev compile dependency)
using aEGLDisplay = void*;
using aEGLSurface = void*;
using aEGLContext = void*;
using aEGLConfig  = void*;
using aEGLDevice  = void*;
using aEGLint     = int32_t;
using aEGLenum    = unsigned int;
using aEGLBoolean = unsigned int;

static constexpr aEGLDisplay aEGL_NO_DISPLAY = nullptr;
static constexpr aEGLSurface aEGL_NO_SURFACE = nullptr;
static constexpr aEGLContext aEGL_NO_CONTEXT = nullptr;
static constexpr aEGLint     aEGL_NONE       = 0x3038;
static constexpr aEGLint     aEGL_WIDTH      = 0x3057;
static constexpr aEGLint     aEGL_HEIGHT     = 0x3056;
static constexpr aEGLint     aEGL_RED_SIZE   = 0x3024;
static constexpr aEGLint     aEGL_GREEN_SIZE = 0x3023;
static constexpr aEGLint     aEGL_BLUE_SIZE  = 0x3022;
static constexpr aEGLint     aEGL_ALPHA_SIZE = 0x3021;
static constexpr aEGLint     aEGL_SURFACE_TYPE    = 0x3033;
static constexpr aEGLint     aEGL_PBUFFER_BIT     = 0x0001;
static constexpr aEGLint     aEGL_RENDERABLE_TYPE = 0x3040;
static constexpr aEGLint     aEGL_OPENGL_BIT      = 0x0008;
static constexpr aEGLenum    aEGL_OPENGL_API      = 0x30A2;
static constexpr aEGLint     aEGL_EXTENSIONS      = 0x3055;
static constexpr aEGLenum    aEGL_PLATFORM_DEVICE_EXT = 0x313F;
static constexpr aEGLint     aEGL_CONTEXT_MAJOR_VERSION = 0x3098;
static constexpr aEGLint     aEGL_CONTEXT_MINOR_VERSION = 0x30FB;
static constexpr aEGLint     aEGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD;
static constexpr aEGLint     aEGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 0x00000001;

struct GlApi {
    bool tried = false;
    bool loaded = false;
    void* glLib = nullptr;
    void* eglLib = nullptr;

    const GLubyte* (*GetString)(GLenum) = nullptr;
    void (*Disable)(GLenum) = nullptr;
    void (*Viewport)(GLint, GLint, GLsizei, GLsizei) = nullptr;
    void (*GenTextures)(GLsizei, GLuint*) = nullptr;
    void (*DeleteTextures)(GLsizei, const GLuint*) = nullptr;
    void (*BindTexture)(GLenum, GLuint) = nullptr;
    void (*TexParameteri)(GLenum, GLenum, GLint) = nullptr;
    void (*TexImage2D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*) = nullptr;
    void (*TexSubImage2D)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void*) = nullptr;
    void (*PixelStorei)(GLenum, GLint) = nullptr;
    void (*ReadPixels)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void*) = nullptr;
    void (*DrawArrays)(GLenum, GLint, GLsizei) = nullptr;
    GLenum (*GetError)() = nullptr;
    void (*Finish)() = nullptr;

    PFNGLACTIVETEXTUREPROC ActiveTexture = nullptr;
    PFNGLCREATESHADERPROC CreateShader = nullptr;
    PFNGLSHADERSOURCEPROC ShaderSource = nullptr;
    PFNGLCOMPILESHADERPROC CompileShader = nullptr;
    PFNGLGETSHADERIVPROC GetShaderiv = nullptr;
    PFNGLGETSHADERINFOLOGPROC GetShaderInfoLog = nullptr;
    PFNGLDELETESHADERPROC DeleteShader = nullptr;
    PFNGLCREATEPROGRAMPROC CreateProgram = nullptr;
    PFNGLATTACHSHADERPROC AttachShader = nullptr;
    PFNGLLINKPROGRAMPROC LinkProgram = nullptr;
    PFNGLGETPROGRAMIVPROC GetProgramiv = nullptr;
    PFNGLGETPROGRAMINFOLOGPROC GetProgramInfoLog = nullptr;
    PFNGLDELETEPROGRAMPROC DeleteProgram = nullptr;
    PFNGLUSEPROGRAMPROC UseProgram = nullptr;
    PFNGLGETUNIFORMLOCATIONPROC GetUniformLocation = nullptr;
    PFNGLUNIFORM1IPROC Uniform1i = nullptr;
    PFNGLUNIFORM1FPROC Uniform1f = nullptr;
    PFNGLUNIFORM2FPROC Uniform2f = nullptr;

    PFNGLGENFRAMEBUFFERSPROC GenFramebuffers = nullptr;
    PFNGLDELETEFRAMEBUFFERSPROC DeleteFramebuffers = nullptr;
    PFNGLBINDFRAMEBUFFERPROC BindFramebuffer = nullptr;
    PFNGLFRAMEBUFFERTEXTURE2DPROC FramebufferTexture2D = nullptr;
    PFNGLCHECKFRAMEBUFFERSTATUSPROC CheckFramebufferStatus = nullptr;

    PFNGLGENVERTEXARRAYSPROC GenVertexArrays = nullptr;
    PFNGLDELETEVERTEXARRAYSPROC DeleteVertexArrays = nullptr;
    PFNGLBINDVERTEXARRAYPROC BindVertexArray = nullptr;

    bool init() {
        if (tried) return loaded;
        tried = true;

        auto findSym = [&](const char* name) -> void* {
            void* p = dlsym(RTLD_DEFAULT, name);
            if (!p && !glLib) {
                glLib = dlopen("libGL.so.1", RTLD_LAZY | RTLD_LOCAL);
                if (!glLib) glLib = dlopen("libOpenGL.so.0", RTLD_LAZY | RTLD_LOCAL);
            }
            if (!p && glLib) p = dlsym(glLib, name);
            return p;
        };

        auto findEglSym = [&](const char* name) -> void* {
            void* p = dlsym(RTLD_DEFAULT, name);
            if (!p && !eglLib) {
                eglLib = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_LOCAL);
                if (!eglLib) eglLib = dlopen("libEGL.so", RTLD_LAZY | RTLD_LOCAL);
            }
            if (!p && eglLib) p = dlsym(eglLib, name);
            return p;
        };

        auto getProc = reinterpret_cast<GlxGetProcFn>(findSym("glXGetProcAddressARB"));
        if (!getProc) getProc = reinterpret_cast<GlxGetProcFn>(findSym("glXGetProcAddress"));
        auto eglProc = reinterpret_cast<EglGetProcFn>(findEglSym("eglGetProcAddress"));

        auto load = [&](auto& fn, const char* name) -> bool {
            void* p = eglProc ? eglProc(name) : nullptr;
            if (!p && getProc) p = getProc(reinterpret_cast<const unsigned char*>(name));
            if (!p) p = findSym(name);
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
            return fn != nullptr;
        };

        bool ok = true;
        load(GetString, "glGetString");
        ok &= load(Disable, "glDisable");
        ok &= load(Viewport, "glViewport");
        ok &= load(GenTextures, "glGenTextures");
        ok &= load(DeleteTextures, "glDeleteTextures");
        ok &= load(BindTexture, "glBindTexture");
        ok &= load(TexParameteri, "glTexParameteri");
        ok &= load(TexImage2D, "glTexImage2D");
        ok &= load(TexSubImage2D, "glTexSubImage2D");
        ok &= load(PixelStorei, "glPixelStorei");
        ok &= load(ReadPixels, "glReadPixels");
        ok &= load(DrawArrays, "glDrawArrays");
        ok &= load(GetError, "glGetError");
        load(Finish, "glFinish");

        ok &= load(ActiveTexture, "glActiveTexture");
        ok &= load(CreateShader, "glCreateShader");
        ok &= load(ShaderSource, "glShaderSource");
        ok &= load(CompileShader, "glCompileShader");
        ok &= load(GetShaderiv, "glGetShaderiv");
        ok &= load(GetShaderInfoLog, "glGetShaderInfoLog");
        ok &= load(DeleteShader, "glDeleteShader");
        ok &= load(CreateProgram, "glCreateProgram");
        ok &= load(AttachShader, "glAttachShader");
        ok &= load(LinkProgram, "glLinkProgram");
        ok &= load(GetProgramiv, "glGetProgramiv");
        ok &= load(GetProgramInfoLog, "glGetProgramInfoLog");
        ok &= load(DeleteProgram, "glDeleteProgram");
        ok &= load(UseProgram, "glUseProgram");
        ok &= load(GetUniformLocation, "glGetUniformLocation");
        ok &= load(Uniform1i, "glUniform1i");
        ok &= load(Uniform1f, "glUniform1f");
        ok &= load(Uniform2f, "glUniform2f");

        ok &= load(GenFramebuffers, "glGenFramebuffers");
        ok &= load(DeleteFramebuffers, "glDeleteFramebuffers");
        ok &= load(BindFramebuffer, "glBindFramebuffer");
        ok &= load(FramebufferTexture2D, "glFramebufferTexture2D");
        ok &= load(CheckFramebufferStatus, "glCheckFramebufferStatus");

        ok &= load(GenVertexArrays, "glGenVertexArrays");
        ok &= load(DeleteVertexArrays, "glDeleteVertexArrays");
        ok &= load(BindVertexArray, "glBindVertexArray");

        loaded = ok;
        return loaded;
    }
};

GlApi& glApi() {
    static GlApi* api = new GlApi(); // Immortal singleton (safe on host dlclose/shutdown)
    return *api;
}

struct GlFboTex {
    GLuint fbo = 0;
    GLuint tex = 0;
    int w = 0, h = 0;
    GLenum internalFmt = GL_RGBA16F;

    void destroy() {
        auto& g = glApi();
        if (fbo) { g.DeleteFramebuffers(1, &fbo); fbo = 0; }
        if (tex) { g.DeleteTextures(1, &tex); tex = 0; }
        w = h = 0;
    }

    bool ensure(int width, int height, GLenum intFmt, GLenum fmt, GLenum type) {
        if (width <= 0 || height <= 0) return false;
        if (fbo && tex && w == width && h == height && internalFmt == intFmt) return true;
        destroy();
        auto& g = glApi();
        g.GenTextures(1, &tex);
        g.BindTexture(GL_TEXTURE_2D, tex);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        g.TexImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(intFmt), width, height, 0, fmt, type, nullptr);

        g.GenFramebuffers(1, &fbo);
        g.BindFramebuffer(GL_FRAMEBUFFER, fbo);
        g.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        GLenum st = g.CheckFramebufferStatus(GL_FRAMEBUFFER);
        g.BindFramebuffer(GL_FRAMEBUFFER, 0);
        if (st != GL_FRAMEBUFFER_COMPLETE) {
            destroy();
            return false;
        }
        w = width;
        h = height;
        internalFmt = intFmt;
        return true;
    }
};

// -------------------------------------------------------------------------
// GLSL 330 Core Shaders
// -------------------------------------------------------------------------
static const char* kFullScreenVS = R"GLSL(
#version 330 core
out vec2 vUV;
void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
                    (gl_VertexID == 2) ? 3.0 : -1.0);
    vUV = 0.5 * pos + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}
)GLSL";

// Downsample source RGBA (bottom-up GL texture) -> top-down RGBA32F (r, g, b, luma) for AI & hash
static const char* kDownsampleAiFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uSrc;
uniform vec2 uHalfTexel; // 0.5 / dstSize in normalized UV (4-tap box anti-aliased downsample)
void main() {
    // Flip Y so ReadPixels row 0 = top of image (exact top-down CV_32FC3 layout!)
    vec2 uv = vec2(vUV.x, 1.0 - vUV.y);
    vec2 o = uHalfTexel * 0.5;
    vec3 c = 0.25 * (
        clamp(texture(uSrc, uv + vec2(-o.x, -o.y)).rgb, 0.0, 1.0) +
        clamp(texture(uSrc, uv + vec2( o.x, -o.y)).rgb, 0.0, 1.0) +
        clamp(texture(uSrc, uv + vec2(-o.x,  o.y)).rgb, 0.0, 1.0) +
        clamp(texture(uSrc, uv + vec2( o.x,  o.y)).rgb, 0.0, 1.0)
    );
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    fragColor = vec4(c, luma);
}
)GLSL";

// GPU Guided Filter Step 1: pack vec4(I, P, I*I, I*P) at <= 640px
static const char* kGuideInitFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uSrc;
uniform sampler2D uMatteTopDown;
void main() {
    vec3 rgb = clamp(texture(uSrc, vUV).rgb, 0.0, 1.0);
    float I = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
    float P = texture(uMatteTopDown, vec2(vUV.x, 1.0 - vUV.y)).r;
    fragColor = vec4(I, P, I * I, I * P);
}
)GLSL";

// Separable 1D box filter (runs H then V) for fast GPU Guided Filter
static const char* kBoxSepFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uStep;
uniform int uRadius;
void main() {
    vec4 acc = texture(uTex, vUV);
    for (int i = 1; i <= 14; ++i) {
        if (i > uRadius) break;
        vec2 off = uStep * float(i);
        acc += texture(uTex, vUV + off) + texture(uTex, vUV - off);
    }
    fragColor = acc / float(2 * uRadius + 1);
}
)GLSL";

// GPU Guided Filter Step 2: compute linear coefficients (a, b)
static const char* kGuideABFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uStats;
uniform float uEps;
void main() {
    vec4 s = texture(uStats, vUV);
    float varI = max(0.0, s.z - s.x * s.x);
    float covIP = s.w - s.x * s.y;
    float a = covIP / (varI + uEps);
    float b = s.y - a * s.x;
    fragColor = vec4(a, b, 0.0, 1.0);
}
)GLSL";

// Stage A (when Choke or Feather active): resolve full-res guided matte + Near/Far + Gamma -> R16F
static const char* kMatteLevelsFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uSrc;
uniform sampler2D uMatteTopDown;
uniform sampler2D uGuideAB;
uniform float uEdgeSnap;
uniform float uNearCut;
uniform float uInvSpan;
uniform float uInvGamma;
void main() {
    float rawM = texture(uMatteTopDown, vec2(vUV.x, 1.0 - vUV.y)).r;
    float m = rawM;
    if (uEdgeSnap > 0.005) {
        vec3 rgb = clamp(texture(uSrc, vUV).rgb, 0.0, 1.0);
        float luma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
        vec2 ab = texture(uGuideAB, vUV).rg;
        float g = ab.x * luma + ab.y;
        m = clamp(mix(rawM, g, uEdgeSnap), 0.0, 1.0);
    }
    m = clamp((m - uNearCut) * uInvSpan, 0.0, 1.0);
    if (abs(uInvGamma - 1.0) > 0.001) {
        m = pow(m, uInvGamma);
    }
    fragColor = vec4(m, 0.0, 0.0, 1.0);
}
)GLSL";

// Elliptical 2D erode/dilate (exact match to cv::MORPH_ELLIPSE for small/half-res radii <= 10)
static const char* kMorphEllipseFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uMatte;
uniform vec2 uTexel;
uniform int uRadius;
uniform int uIsDilate;
void main() {
    float best = (uIsDilate != 0) ? 0.0 : 1.0;
    float r2 = float(uRadius * uRadius) + 0.25;
    for (int dy = -10; dy <= 10; ++dy) {
        if (abs(dy) > uRadius) continue;
        for (int dx = -10; dx <= 10; ++dx) {
            if (abs(dx) > uRadius) continue;
            if (float(dx * dx + dy * dy) > r2) continue;
            float v = texture(uMatte, vUV + vec2(float(dx), float(dy)) * uTexel).r;
            best = (uIsDilate != 0) ? max(best, v) : min(best, v);
        }
    }
    fragColor = vec4(best, 0.0, 0.0, 1.0);
}
)GLSL";

// Separable 1D Gaussian blur (used for 3x3 choke soften & Edge Feather up to radius 40)
static const char* kGaussSepFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uStep;
uniform int uRadius;
uniform float uInvTwoSigma2;
void main() {
    float acc = texture(uTex, vUV).r;
    float wSum = 1.0;
    for (int i = 1; i <= 40; ++i) {
        if (i > uRadius) break;
        float fi = float(i);
        float w = exp(-(fi * fi) * uInvTwoSigma2);
        vec2 off = uStep * fi;
        acc += (texture(uTex, vUV + off).r + texture(uTex, vUV - off).r) * w;
        wSum += 2.0 * w;
    }
    fragColor = vec4(clamp(acc / wSum, 0.0, 1.0), 0.0, 0.0, 1.0);
}
)GLSL";

// Final compositing pass (can EITHER read pre-shaped matte OR evaluate guided+levels inline in 1 pass!)
static const char* kCompositeFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uSrc;
uniform sampler2D uMatteTopDown;
uniform sampler2D uGuideAB;
uniform sampler2D uShapedMatte; // bottom-up GL texture when uUseShaped != 0
uniform int uUseShaped;
uniform int uPassThrough;
uniform float uEdgeSnap;
uniform float uNearCut;
uniform float uInvSpan;
uniform float uInvGamma;
uniform int uInvert;
uniform int uOutputMode; // 0=Premul, 1=Straight, 2=B&W Matte, 3=Red Overlay, 4=Pass-Through

void main() {
    vec4 src = texture(uSrc, vUV);
    if (uPassThrough != 0 || uOutputMode == 4) {
        fragColor = src;
        return;
    }

    float m;
    if (uUseShaped != 0) {
        m = clamp(texture(uShapedMatte, vUV).r, 0.0, 1.0);
    } else {
        float rawM = texture(uMatteTopDown, vec2(vUV.x, 1.0 - vUV.y)).r;
        m = rawM;
        if (uEdgeSnap > 0.005) {
            vec3 rgb = clamp(src.rgb, 0.0, 1.0);
            float luma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
            vec2 ab = texture(uGuideAB, vUV).rg;
            float g = ab.x * luma + ab.y;
            m = clamp(mix(rawM, g, uEdgeSnap), 0.0, 1.0);
        }
        m = clamp((m - uNearCut) * uInvSpan, 0.0, 1.0);
        if (abs(uInvGamma - 1.0) > 0.001) {
            m = pow(m, uInvGamma);
        }
    }

    if (uInvert != 0) {
        m = 1.0 - m;
    }
    m = clamp(m, 0.0, 1.0);

    if (uOutputMode == 0) {
        fragColor = vec4(src.rgb * m, src.a * m);
    } else if (uOutputMode == 1) {
        fragColor = vec4(src.rgb, src.a * m);
    } else if (uOutputMode == 2) {
        fragColor = vec4(m, m, m, 1.0);
    } else {
        float tint = m * 0.55;
        vec3 ov = src.rgb * (1.0 - tint) + vec3(1.0, 0.12, 0.12) * tint;
        fragColor = vec4(ov, src.a);
    }
}
)GLSL";

GLuint compileShader(GLenum type, const char* src) {
    auto& g = glApi();
    GLuint s = g.CreateShader(type);
    g.ShaderSource(s, 1, &src, nullptr);
    g.CompileShader(s);
    GLint ok = 0;
    g.GetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        g.DeleteShader(s);
        return 0;
    }
    return s;
}

GLuint linkProgram(const char* vsSrc, const char* fsSrc) {
    auto& g = glApi();
    GLuint vs = compileShader(GL_VERTEX_SHADER, vsSrc);
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) {
        if (vs) g.DeleteShader(vs);
        if (fs) g.DeleteShader(fs);
        return 0;
    }
    GLuint p = g.CreateProgram();
    g.AttachShader(p, vs);
    g.AttachShader(p, fs);
    g.LinkProgram(p);
    g.DeleteShader(vs);
    g.DeleteShader(fs);
    GLint ok = 0;
    g.GetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        g.DeleteProgram(p);
        return 0;
    }
    return p;
}

struct ShaderState {
    GLuint vao = 0;
    GLuint progDownAi = 0;
    GLuint progGuideInit = 0;
    GLuint progBoxSep = 0;
    GLuint progGuideAB = 0;
    GLuint progLevels = 0;
    GLuint progMorph = 0;
    GLuint progGauss = 0;
    GLuint progComposite = 0;

    GlFboTex fboDownAi;
    GlFboTex fboGuideA, fboGuideB;
    GlFboTex fboMatteA, fboMatteB;
    GlFboTex fboHalfA, fboHalfB;
    GLuint rawMatteTex = 0;
    int rawMatteW = 0, rawMatteH = 0;

    bool init() {
        auto& g = glApi();
        g.GenVertexArrays(1, &vao);
        progDownAi    = linkProgram(kFullScreenVS, kDownsampleAiFS);
        progGuideInit = linkProgram(kFullScreenVS, kGuideInitFS);
        progBoxSep    = linkProgram(kFullScreenVS, kBoxSepFS);
        progGuideAB   = linkProgram(kFullScreenVS, kGuideABFS);
        progLevels    = linkProgram(kFullScreenVS, kMatteLevelsFS);
        progMorph     = linkProgram(kFullScreenVS, kMorphEllipseFS);
        progGauss     = linkProgram(kFullScreenVS, kGaussSepFS);
        progComposite = linkProgram(kFullScreenVS, kCompositeFS);
        return vao && progDownAi && progGuideInit && progBoxSep && progGuideAB &&
               progLevels && progMorph && progGauss && progComposite;
    }

    void uploadRawMatte(const cv::Mat& m32f) {
        auto& g = glApi();
        cv::Mat cont = m32f.isContinuous() ? m32f : m32f.clone();
        const int mw = cont.cols;
        const int mh = cont.rows;
        if (!rawMatteTex) {
            g.GenTextures(1, &rawMatteTex);
            g.BindTexture(GL_TEXTURE_2D, rawMatteTex);
            g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        } else {
            g.BindTexture(GL_TEXTURE_2D, rawMatteTex);
        }
        g.PixelStorei(GL_UNPACK_ALIGNMENT, 1);
        g.PixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        if (mw != rawMatteW || mh != rawMatteH) {
            g.TexImage2D(GL_TEXTURE_2D, 0, GL_R32F, mw, mh, 0, GL_RED, GL_FLOAT, cont.ptr<float>(0));
            rawMatteW = mw;
            rawMatteH = mh;
        } else {
            g.TexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, mw, mh, GL_RED, GL_FLOAT, cont.ptr<float>(0));
        }
        g.BindTexture(GL_TEXTURE_2D, 0);
    }

    void drawQuad(int w, int h) {
        auto& g = glApi();
        g.Viewport(0, 0, w, h);
        g.BindVertexArray(vao);
        g.DrawArrays(GL_TRIANGLES, 0, 3);
    }

    void runBoxSep(GlFboTex& src, GlFboTex& tmp, int radius) {
        auto& g = glApi();
        g.UseProgram(progBoxSep);
        g.Uniform1i(g.GetUniformLocation(progBoxSep, "uTex"), 0);
        g.Uniform1i(g.GetUniformLocation(progBoxSep, "uRadius"), radius);
        // Horizontal
        g.BindFramebuffer(GL_FRAMEBUFFER, tmp.fbo);
        g.ActiveTexture(GL_TEXTURE0);
        g.BindTexture(GL_TEXTURE_2D, src.tex);
        g.Uniform2f(g.GetUniformLocation(progBoxSep, "uStep"), 1.0f / static_cast<float>(src.w), 0.0f);
        drawQuad(tmp.w, tmp.h);
        // Vertical back into src
        g.BindFramebuffer(GL_FRAMEBUFFER, src.fbo);
        g.ActiveTexture(GL_TEXTURE0);
        g.BindTexture(GL_TEXTURE_2D, tmp.tex);
        g.Uniform2f(g.GetUniformLocation(progBoxSep, "uStep"), 0.0f, 1.0f / static_cast<float>(tmp.h));
        drawQuad(src.w, src.h);
    }

    void runGaussSep(GlFboTex& src, GlFboTex& tmp, int radius, float sigma) {
        auto& g = glApi();
        const float invTwoSig2 = 1.0f / std::max(1e-5f, 2.0f * sigma * sigma);
        g.UseProgram(progGauss);
        g.Uniform1i(g.GetUniformLocation(progGauss, "uTex"), 0);
        g.Uniform1i(g.GetUniformLocation(progGauss, "uRadius"), radius);
        g.Uniform1f(g.GetUniformLocation(progGauss, "uInvTwoSigma2"), invTwoSig2);
        // Horizontal
        g.BindFramebuffer(GL_FRAMEBUFFER, tmp.fbo);
        g.ActiveTexture(GL_TEXTURE0);
        g.BindTexture(GL_TEXTURE_2D, src.tex);
        g.Uniform2f(g.GetUniformLocation(progGauss, "uStep"), 1.0f / static_cast<float>(src.w), 0.0f);
        drawQuad(tmp.w, tmp.h);
        // Vertical back into src
        g.BindFramebuffer(GL_FRAMEBUFFER, src.fbo);
        g.ActiveTexture(GL_TEXTURE0);
        g.BindTexture(GL_TEXTURE_2D, tmp.tex);
        g.Uniform2f(g.GetUniformLocation(progGauss, "uStep"), 0.0f, 1.0f / static_cast<float>(tmp.h));
        drawQuad(src.w, src.h);
    }

    GLuint runGuidedFilter(GLuint srcTex, int fullW, int fullH, float snap) {
        auto& g = glApi();
        const int maxDim = std::max(fullW, fullH);
        int subW = fullW, subH = fullH;
        if (maxDim > 640) {
            const float sc = 640.0f / static_cast<float>(maxDim);
            subW = std::max(32, static_cast<int>(std::lround(fullW * sc)));
            subH = std::max(32, static_cast<int>(std::lround(fullH * sc)));
        }
        if (!fboGuideA.ensure(subW, subH, GL_RGBA32F, GL_RGBA, GL_FLOAT)) return 0;
        if (!fboGuideB.ensure(subW, subH, GL_RGBA32F, GL_RGBA, GL_FLOAT)) return 0;

        const int workLong = std::max(subW, subH);
        const int r = std::max(2, std::min(12, static_cast<int>(std::lround(workLong * (0.005f + 0.007f * snap)))));
        const float eps = 0.012f * (1.0f - snap) + 0.0008f * snap;

        // 1. Pack (I, P, I*I, I*P) -> fboGuideA
        g.BindFramebuffer(GL_FRAMEBUFFER, fboGuideA.fbo);
        g.UseProgram(progGuideInit);
        g.ActiveTexture(GL_TEXTURE0);
        g.BindTexture(GL_TEXTURE_2D, srcTex);
        g.Uniform1i(g.GetUniformLocation(progGuideInit, "uSrc"), 0);
        g.ActiveTexture(GL_TEXTURE1);
        g.BindTexture(GL_TEXTURE_2D, rawMatteTex);
        g.Uniform1i(g.GetUniformLocation(progGuideInit, "uMatteTopDown"), 1);
        drawQuad(subW, subH);

        // 2. Box filter stats -> fboGuideA
        runBoxSep(fboGuideA, fboGuideB, r);

        // 3. Compute (a, b) -> fboGuideB
        g.BindFramebuffer(GL_FRAMEBUFFER, fboGuideB.fbo);
        g.UseProgram(progGuideAB);
        g.ActiveTexture(GL_TEXTURE0);
        g.BindTexture(GL_TEXTURE_2D, fboGuideA.tex);
        g.Uniform1i(g.GetUniformLocation(progGuideAB, "uStats"), 0);
        g.Uniform1f(g.GetUniformLocation(progGuideAB, "uEps"), eps);
        drawQuad(subW, subH);

        // 4. Box filter (a, b) -> fboGuideB (using fboGuideA as temp)
        runBoxSep(fboGuideB, fboGuideA, r);
        return fboGuideB.tex;
    }
};

// =========================================================================
// Dedicated Persistent Headless EGL GPU Worker Thread
// =========================================================================
struct EglOffloadEngine {
    std::mutex apiMtx;

    std::mutex workMtx;
    std::condition_variable workCv;
    std::condition_variable doneCv;
    bool workerStarted = false;
    bool initDone = false;
    bool ready = false;
    std::function<void()> pendingJob;
    bool hasJob = false;
    bool jobDone = false;

    void* eglLib = nullptr;
    void* (*GetProcAddress)(const char*) = nullptr;
    aEGLDisplay (*GetDisplay)(void*) = nullptr;
    aEGLBoolean (*Initialize)(aEGLDisplay, aEGLint*, aEGLint*) = nullptr;
    aEGLBoolean (*BindAPI)(aEGLenum) = nullptr;
    aEGLBoolean (*ChooseConfig)(aEGLDisplay, const aEGLint*, aEGLConfig*, aEGLint, aEGLint*) = nullptr;
    aEGLSurface (*CreatePbufferSurface)(aEGLDisplay, aEGLConfig, const aEGLint*) = nullptr;
    aEGLContext (*CreateContext)(aEGLDisplay, aEGLConfig, aEGLContext, const aEGLint*) = nullptr;
    aEGLBoolean (*MakeCurrent)(aEGLDisplay, aEGLSurface, aEGLSurface, aEGLContext) = nullptr;

    aEGLDisplay dpy = aEGL_NO_DISPLAY;
    aEGLSurface surf = aEGL_NO_SURFACE;
    aEGLContext ctx = aEGL_NO_CONTEXT;
    std::string gpuName;

    ShaderState shaders;

    // Reusable 2-slot GPU I/O texture pool (lets Thread B run GPU while Thread A runs AI!)
    static constexpr int kNumSlots = 2;
    struct IoSlot {
        bool inUse = false;
        GLuint srcTex = 0;
        GLuint dstTex = 0;
        GLuint dstFbo = 0;
        int texW = 0, texH = 0;
        PixelDepth texDepth = PixelDepth::Unknown;
    };
    IoSlot slots[kNumSlots];
    std::mutex slotMtx;
    std::condition_variable slotCv;
    std::vector<uint8_t> stagingBuf;
    std::vector<float> downAiBuf;

    int acquireSlot() {
        std::unique_lock<std::mutex> lk(slotMtx);
        slotCv.wait(lk, [&] {
            for (int i = 0; i < kNumSlots; ++i) if (!slots[i].inUse) return true;
            return false;
        });
        for (int i = 0; i < kNumSlots; ++i) {
            if (!slots[i].inUse) { slots[i].inUse = true; return i; }
        }
        return 0;
    }

    void releaseSlot(int idx) {
        {
            std::lock_guard<std::mutex> lk(slotMtx);
            if (idx >= 0 && idx < kNumSlots) slots[idx].inUse = false;
        }
        slotCv.notify_one();
    }

    struct SlotGuard {
        EglOffloadEngine& eng;
        int idx = -1;
        explicit SlotGuard(EglOffloadEngine& e) : eng(e), idx(e.acquireSlot()) {}
        ~SlotGuard() { if (idx >= 0) eng.releaseSlot(idx); }
    };

    static bool isSoftwareRenderer(const std::string& s) {
        std::string lo = s;
        for (char& c : lo) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        return (lo.find("llvmpipe") != std::string::npos) ||
               (lo.find("softpipe") != std::string::npos) ||
               (lo.find("swrast") != std::string::npos);
    }

    bool initOnWorkerThread() {
        eglLib = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!eglLib) eglLib = dlopen("libEGL.so", RTLD_LAZY | RTLD_LOCAL);
        if (!eglLib) return false;

        auto loadEgl = [&](auto& fn, const char* name) -> bool {
            void* p = dlsym(eglLib, name);
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
            return fn != nullptr;
        };

        bool ok = true;
        ok &= loadEgl(GetProcAddress, "eglGetProcAddress");
        ok &= loadEgl(GetDisplay, "eglGetDisplay");
        ok &= loadEgl(Initialize, "eglInitialize");
        ok &= loadEgl(BindAPI, "eglBindAPI");
        ok &= loadEgl(ChooseConfig, "eglChooseConfig");
        ok &= loadEgl(CreatePbufferSurface, "eglCreatePbufferSurface");
        ok &= loadEgl(CreateContext, "eglCreateContext");
        ok &= loadEgl(MakeCurrent, "eglMakeCurrent");
        if (!ok) return false;

        auto tryDisplay = [&](aEGLDisplay candDpy) -> bool {
            if (!candDpy) return false;
            aEGLint maj = 0, min = 0;
            if (!Initialize(candDpy, &maj, &min)) return false;
            if (!BindAPI(aEGL_OPENGL_API)) return false;

            const aEGLint cfgAttribs[] = {
                aEGL_SURFACE_TYPE, aEGL_PBUFFER_BIT,
                aEGL_RENDERABLE_TYPE, aEGL_OPENGL_BIT,
                aEGL_RED_SIZE, 8, aEGL_GREEN_SIZE, 8, aEGL_BLUE_SIZE, 8, aEGL_ALPHA_SIZE, 8,
                aEGL_NONE
            };
            aEGLConfig cfg = nullptr;
            aEGLint nCfg = 0;
            if (!ChooseConfig(candDpy, cfgAttribs, &cfg, 1, &nCfg) || nCfg < 1 || !cfg) return false;

            const aEGLint pbAttribs[] = { aEGL_WIDTH, 1, aEGL_HEIGHT, 1, aEGL_NONE };
            aEGLSurface candSurf = CreatePbufferSurface(candDpy, cfg, pbAttribs);
            if (!candSurf) return false;

            const aEGLint ctxAttribs[] = {
                aEGL_CONTEXT_MAJOR_VERSION, 3,
                aEGL_CONTEXT_MINOR_VERSION, 3,
                aEGL_CONTEXT_OPENGL_PROFILE_MASK, aEGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                aEGL_NONE
            };
            aEGLContext candCtx = CreateContext(candDpy, cfg, aEGL_NO_CONTEXT, ctxAttribs);
            if (!candCtx) return false;

            if (!MakeCurrent(candDpy, candSurf, candSurf, candCtx)) return false;

            auto& g = glApi();
            if (!g.init()) {
                MakeCurrent(candDpy, aEGL_NO_SURFACE, aEGL_NO_SURFACE, aEGL_NO_CONTEXT);
                return false;
            }
            const GLubyte* ren = g.GetString ? g.GetString(GL_RENDERER) : nullptr;
            std::string renStr = ren ? std::string(reinterpret_cast<const char*>(ren)) : "";
            if (renStr.empty() || isSoftwareRenderer(renStr)) {
                MakeCurrent(candDpy, aEGL_NO_SURFACE, aEGL_NO_SURFACE, aEGL_NO_CONTEXT);
                return false;
            }

            g.Disable(GL_BLEND);
            g.Disable(GL_DEPTH_TEST);
            g.Disable(GL_SCISSOR_TEST);
            g.Disable(GL_CULL_FACE);

            if (!shaders.init()) {
                MakeCurrent(candDpy, aEGL_NO_SURFACE, aEGL_NO_SURFACE, aEGL_NO_CONTEXT);
                return false;
            }

            dpy = candDpy;
            surf = candSurf;
            ctx = candCtx;
            gpuName = renStr;
            return true;
        };

        using QueryDevsFn = aEGLBoolean (*)(aEGLint, aEGLDevice*, aEGLint*);
        using GetPlatDpyFn = aEGLDisplay (*)(aEGLenum, void*, const aEGLint*);
        using QueryDevStrFn = const char* (*)(aEGLDevice, aEGLint);
        auto queryDevs = reinterpret_cast<QueryDevsFn>(GetProcAddress("eglQueryDevicesEXT"));
        auto getPlatDpy = reinterpret_cast<GetPlatDpyFn>(GetProcAddress("eglGetPlatformDisplayEXT"));
        auto queryDevStr = reinterpret_cast<QueryDevStrFn>(GetProcAddress("eglQueryDeviceStringEXT"));

        if (queryDevs && getPlatDpy) {
            aEGLDevice devs[16];
            aEGLint nDevs = 0;
            if (queryDevs(16, devs, &nDevs) && nDevs > 0) {
                struct Cand { int score; aEGLDevice dev; };
                std::vector<Cand> cands;
                for (aEGLint i = 0; i < nDevs; ++i) {
                    const char* exts = queryDevStr ? queryDevStr(devs[i], aEGL_EXTENSIONS) : "";
                    std::string es = exts ? std::string(exts) : "";
                    if (es.find("EGL_MESA_device_software") != std::string::npos) continue;
                    int score = 10;
                    if (es.find("EGL_NV_device_cuda") != std::string::npos) score = 100;
                    else if (es.find("EGL_EXT_device_drm") != std::string::npos) score = 50;
                    cands.push_back({score, devs[i]});
                }
                std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
                for (const auto& c : cands) {
                    aEGLDisplay cd = getPlatDpy(aEGL_PLATFORM_DEVICE_EXT, c.dev, nullptr);
                    if (tryDisplay(cd)) return true;
                }
            }
        }

        aEGLDisplay defDpy = GetDisplay(nullptr);
        return tryDisplay(defDpy);
    }

    void workerLoop() {
        bool ok = initOnWorkerThread();
        {
            std::lock_guard<std::mutex> lk(workMtx);
            ready = ok;
            initDone = true;
        }
        doneCv.notify_all();
        if (!ok) return;

        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(workMtx);
                workCv.wait(lk, [&] { return hasJob; });
                job = std::move(pendingJob);
                hasJob = false;
            }
            if (job) job();
            {
                std::lock_guard<std::mutex> lk(workMtx);
                jobDone = true;
            }
            doneCv.notify_one();
        }
    }

    bool ensureReady() {
        std::unique_lock<std::mutex> lk(workMtx);
        if (!workerStarted) {
            workerStarted = true;
            std::thread([this]() { this->workerLoop(); }).detach();
        }
        doneCv.wait(lk, [&] { return initDone; });
        return ready;
    }

    void runOnGpuThread(std::function<void()> job) {
        std::lock_guard<std::mutex> apiLk(apiMtx);
        {
            std::lock_guard<std::mutex> lk(workMtx);
            pendingJob = std::move(job);
            jobDone = false;
            hasJob = true;
        }
        workCv.notify_one();
        std::unique_lock<std::mutex> lk(workMtx);
        doneCv.wait(lk, [&] { return jobDone; });
    }

    static void glFormatsForDepth(PixelDepth d, GLint& internalFmt, GLenum& glType, int& pxBytes) {
        if (d == PixelDepth::Float32) {
            internalFmt = GL_RGBA32F; glType = GL_FLOAT; pxBytes = 16;
        } else if (d == PixelDepth::Short16) {
            internalFmt = GL_RGBA16; glType = GL_UNSIGNED_SHORT; pxBytes = 8;
        } else {
            internalFmt = GL_RGBA8; glType = GL_UNSIGNED_BYTE; pxBytes = 4;
        }
    }

    static void allocTex2D(GLuint& tex, int w, int h, GLint intFmt, GLenum glType) {
        auto& g = glApi();
        if (tex) { g.DeleteTextures(1, &tex); tex = 0; }
        g.GenTextures(1, &tex);
        g.BindTexture(GL_TEXTURE_2D, tex);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        g.TexImage2D(GL_TEXTURE_2D, 0, intFmt, w, h, 0, GL_RGBA, glType, nullptr);
        g.BindTexture(GL_TEXTURE_2D, 0);
    }

    bool ensureSlotTextures(int slotIdx, int w, int h, PixelDepth d) {
        auto& g = glApi();
        IoSlot& sl = slots[slotIdx];
        if (sl.srcTex && sl.dstTex && sl.dstFbo && sl.texW == w && sl.texH == h && sl.texDepth == d) return true;
        if (sl.dstFbo) { g.DeleteFramebuffers(1, &sl.dstFbo); sl.dstFbo = 0; }

        GLint intFmt = GL_RGBA8; GLenum glType = GL_UNSIGNED_BYTE; int pxBytes = 4;
        glFormatsForDepth(d, intFmt, glType, pxBytes);
        allocTex2D(sl.srcTex, w, h, intFmt, glType);
        allocTex2D(sl.dstTex, w, h, intFmt, glType);

        g.GenFramebuffers(1, &sl.dstFbo);
        g.BindFramebuffer(GL_FRAMEBUFFER, sl.dstFbo);
        g.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sl.dstTex, 0);
        GLenum st = g.CheckFramebufferStatus(GL_FRAMEBUFFER);
        g.BindFramebuffer(GL_FRAMEBUFFER, 0);
        if (st != GL_FRAMEBUFFER_COMPLETE) return false;

        sl.texW = w; sl.texH = h; sl.texDepth = d;
        return true;
    }

    void uploadOfxToTex(GLuint tex, const uint8_t* srcData, int srcRowBytes, PixelDepth d, int w, int h, bool flipY) {
        auto& g = glApi();
        GLint intFmt = GL_RGBA8; GLenum glType = GL_UNSIGNED_BYTE; int pxBytes = 4;
        glFormatsForDepth(d, intFmt, glType, pxBytes);
        g.BindTexture(GL_TEXTURE_2D, tex);
        g.PixelStorei(GL_UNPACK_ALIGNMENT, 1);

        // OpenFX flipY==true with positive rowBytes has row 0 = bottom (EXACT OpenGL native layout!)
        if (flipY && srcRowBytes > 0 && (srcRowBytes % pxBytes == 0)) {
            g.PixelStorei(GL_UNPACK_ROW_LENGTH, srcRowBytes / pxBytes);
            g.TexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, glType, srcData);
            g.PixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        } else {
            const size_t tightRow = static_cast<size_t>(w) * static_cast<size_t>(pxBytes);
            stagingBuf.resize(tightRow * static_cast<size_t>(h));
            for (int glY = 0; glY < h; ++glY) {
                const int srcRowIdx = flipY ? glY : (h - 1 - glY);
                const uint8_t* sr = srcData + static_cast<ptrdiff_t>(srcRowIdx) * static_cast<ptrdiff_t>(srcRowBytes);
                std::memcpy(stagingBuf.data() + static_cast<size_t>(glY) * tightRow, sr, tightRow);
            }
            g.PixelStorei(GL_UNPACK_ROW_LENGTH, 0);
            g.TexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, glType, stagingBuf.data());
        }
        g.BindTexture(GL_TEXTURE_2D, 0);
    }

    void readbackFboToOfx(GLuint fbo, uint8_t* dstData, int dstRowBytes, PixelDepth d, int w, int h, bool flipY) {
        auto& g = glApi();
        GLint intFmt = GL_RGBA8; GLenum glType = GL_UNSIGNED_BYTE; int pxBytes = 4;
        glFormatsForDepth(d, intFmt, glType, pxBytes);
        g.BindFramebuffer(GL_FRAMEBUFFER, fbo);
        g.PixelStorei(GL_PACK_ALIGNMENT, 1);

        if (flipY && dstRowBytes > 0 && (dstRowBytes % pxBytes == 0)) {
            g.PixelStorei(GL_PACK_ROW_LENGTH, dstRowBytes / pxBytes);
            g.ReadPixels(0, 0, w, h, GL_RGBA, glType, dstData);
            g.PixelStorei(GL_PACK_ROW_LENGTH, 0);
        } else {
            const size_t tightRow = static_cast<size_t>(w) * static_cast<size_t>(pxBytes);
            stagingBuf.resize(tightRow * static_cast<size_t>(h));
            g.PixelStorei(GL_PACK_ROW_LENGTH, 0);
            g.ReadPixels(0, 0, w, h, GL_RGBA, glType, stagingBuf.data());
            for (int glY = 0; glY < h; ++glY) {
                const int dstRowIdx = flipY ? glY : (h - 1 - glY);
                uint8_t* dr = dstData + static_cast<ptrdiff_t>(dstRowIdx) * static_cast<ptrdiff_t>(dstRowBytes);
                std::memcpy(dr, stagingBuf.data() + static_cast<size_t>(glY) * tightRow, tightRow);
            }
        }
        g.BindFramebuffer(GL_FRAMEBUFFER, 0);
    }
};

EglOffloadEngine& eglEngine() {
    static auto* eng = new EglOffloadEngine(); // Immortal singleton (safe on host dlclose)
    return *eng;
}

} // namespace

AimaskGL& AimaskGL::instance() {
    static AimaskGL* inst = new AimaskGL();
    return *inst;
}

bool AimaskGL::isAvailable() {
    return eglEngine().ensureReady();
}

std::string AimaskGL::gpuName() {
    auto& eng = eglEngine();
    if (!eng.ensureReady()) return {};
    return eng.gpuName;
}

bool AimaskGL::renderCpuOffload(
    const uint8_t* srcData, int srcRowBytes,
    uint8_t* dstData, int dstRowBytes,
    PixelDepth depth, int w, int h, bool flipY,
    const MatteShapeParams& shape,
    int outputMode,
    int aiMaxLongSide,
    const std::function<cv::Mat(const cv::Mat& tinyRgb32f, const cv::Mat& tinyLuma32f)>& aiCallback,
    GpuTiming* outTiming) {
    auto& eng = eglEngine();
    if (!eng.ensureReady()) return false;

    const auto tStart = std::chrono::steady_clock::now();
    EglOffloadEngine::SlotGuard slot(eng);
    const int sIdx = slot.idx;

    const int targetLong = std::max(320, std::min(1024, aiMaxLongSide));
    const int maxDim = std::max(w, h);
    int aiW = w, aiH = h;
    if (maxDim > targetLong) {
        const float sc = static_cast<float>(targetLong) / static_cast<float>(maxDim);
        aiW = std::max(32, static_cast<int>(std::lround(w * sc)));
        aiH = std::max(32, static_cast<int>(std::lround(h * sc)));
    }

    cv::Mat tinyRgb32f(aiH, aiW, CV_32FC3);
    cv::Mat tinyLuma32f(aiH, aiW, CV_32FC1);
    bool stage1Ok = false;

    // ---- STAGE 1 (EGL Worker Thread): Upload src + GPU downsample to tiny RGB + Luma ----
    const auto tUp0 = std::chrono::steady_clock::now();
    eng.runOnGpuThread([&]() {
        if (!eng.ensureSlotTextures(sIdx, w, h, depth)) return;
        eng.uploadOfxToTex(eng.slots[sIdx].srcTex, srcData, srcRowBytes, depth, w, h, flipY);

        auto& g = glApi();
        auto& sh = eng.shaders;
        if (!sh.fboDownAi.ensure(aiW, aiH, GL_RGBA32F, GL_RGBA, GL_FLOAT)) return;

        g.BindFramebuffer(GL_FRAMEBUFFER, sh.fboDownAi.fbo);
        g.UseProgram(sh.progDownAi);
        g.ActiveTexture(GL_TEXTURE0);
        g.BindTexture(GL_TEXTURE_2D, eng.slots[sIdx].srcTex);
        g.Uniform1i(g.GetUniformLocation(sh.progDownAi, "uSrc"), 0);
        g.Uniform2f(g.GetUniformLocation(sh.progDownAi, "uHalfTexel"),
                    0.5f / static_cast<float>(aiW), 0.5f / static_cast<float>(aiH));
        sh.drawQuad(aiW, aiH);

        eng.downAiBuf.resize(static_cast<size_t>(aiW) * static_cast<size_t>(aiH) * 4);
        g.PixelStorei(GL_PACK_ALIGNMENT, 1);
        g.PixelStorei(GL_PACK_ROW_LENGTH, 0);
        g.ReadPixels(0, 0, aiW, aiH, GL_RGBA, GL_FLOAT, eng.downAiBuf.data());
        g.BindFramebuffer(GL_FRAMEBUFFER, 0);

        // Unpack interleaved (R, G, B, Luma) -> top-down tinyRgb32f + tinyLuma32f
        const float* srcP = eng.downAiBuf.data();
        cv::Vec3f* rgbP = tinyRgb32f.ptr<cv::Vec3f>(0);
        float* lumP = tinyLuma32f.ptr<float>(0);
        const size_t N = static_cast<size_t>(aiW) * static_cast<size_t>(aiH);
        for (size_t i = 0; i < N; ++i) {
            rgbP[i][0] = srcP[i * 4 + 0];
            rgbP[i][1] = srcP[i * 4 + 1];
            rgbP[i][2] = srcP[i * 4 + 2];
            lumP[i]    = srcP[i * 4 + 3];
        }
        stage1Ok = true;
    });
    const auto tUp1 = std::chrono::steady_clock::now();
    if (!stage1Ok) return false;

    // ---- STAGE 2 (Caller Thread, GPU Lock FREE!): Run ONNX AI / Cache / Temporal EMA ----
    const auto tAi0 = std::chrono::steady_clock::now();
    cv::Mat rawMatte = aiCallback ? aiCallback(tinyRgb32f, tinyLuma32f) : cv::Mat();
    const auto tAi1 = std::chrono::steady_clock::now();

    // ---- STAGE 3 (EGL Worker Thread): GPU Guided Filter + Matte Shaping + Compositing + Readback ----
    double gpuMs = 0.0;
    double rdMs = 0.0;
    bool stage3Ok = false;

    eng.runOnGpuThread([&]() {
        const auto tG0 = std::chrono::steady_clock::now();
        auto& g = glApi();
        auto& sh = eng.shaders;
        const GLuint srcTex = eng.slots[sIdx].srcTex;
        const GLuint dstFbo = eng.slots[sIdx].dstFbo;

        const bool passThrough = rawMatte.empty() || (outputMode == 4);

        const float snap = std::max(0.0f, std::min(1.0f, shape.edgeSnap));
        const float lo = std::max(0.0f, std::min(0.99f, shape.nearCut));
        const float hi = std::max(lo + 0.01f, std::min(1.0f, shape.farCut));
        const float invSpan = 1.0f / (hi - lo);
        const float invGamma = 1.0f / std::max(0.15f, std::min(5.0f, shape.gamma));

        const bool needChoke = !passThrough && (std::abs(shape.choke) > 0.25f);
        const bool needFeather = !passThrough && (shape.feather > 0.25f);
        const bool needIntermediate = needChoke || needFeather;

        GLuint guideTex = 0;
        GLuint shapedTex = 0;

        if (!passThrough) {
            sh.uploadRawMatte(rawMatte);
            if (snap > 0.005f) {
                guideTex = sh.runGuidedFilter(srcTex, w, h, snap);
            }

            if (needIntermediate) {
                if (!sh.fboMatteA.ensure(w, h, GL_R16F, GL_RED, GL_FLOAT)) return;
                if (!sh.fboMatteB.ensure(w, h, GL_R16F, GL_RED, GL_FLOAT)) return;

                // 3a. Resolve full-res guided matte + Near/Far + Gamma -> fboMatteA
                g.BindFramebuffer(GL_FRAMEBUFFER, sh.fboMatteA.fbo);
                g.UseProgram(sh.progLevels);
                g.ActiveTexture(GL_TEXTURE0);
                g.BindTexture(GL_TEXTURE_2D, srcTex);
                g.Uniform1i(g.GetUniformLocation(sh.progLevels, "uSrc"), 0);
                g.ActiveTexture(GL_TEXTURE1);
                g.BindTexture(GL_TEXTURE_2D, sh.rawMatteTex);
                g.Uniform1i(g.GetUniformLocation(sh.progLevels, "uMatteTopDown"), 1);
                g.ActiveTexture(GL_TEXTURE2);
                g.BindTexture(GL_TEXTURE_2D, guideTex ? guideTex : sh.rawMatteTex);
                g.Uniform1i(g.GetUniformLocation(sh.progLevels, "uGuideAB"), 2);
                g.Uniform1f(g.GetUniformLocation(sh.progLevels, "uEdgeSnap"), guideTex ? snap : 0.0f);
                g.Uniform1f(g.GetUniformLocation(sh.progLevels, "uNearCut"), lo);
                g.Uniform1f(g.GetUniformLocation(sh.progLevels, "uInvSpan"), invSpan);
                g.Uniform1f(g.GetUniformLocation(sh.progLevels, "uInvGamma"), invGamma);
                sh.drawQuad(w, h);

                // 3b. Optional Choke / Grow (exact elliptical erode/dilate + subtle 3x3 soften)
                if (needChoke) {
                    const int rad = std::max(1, std::min(20, static_cast<int>(std::lround(std::abs(shape.choke)))));
                    const int isDilate = (shape.choke > 0.0f) ? 1 : 0;

                    if (rad <= 8) {
                        g.BindFramebuffer(GL_FRAMEBUFFER, sh.fboMatteB.fbo);
                        g.UseProgram(sh.progMorph);
                        g.ActiveTexture(GL_TEXTURE0);
                        g.BindTexture(GL_TEXTURE_2D, sh.fboMatteA.tex);
                        g.Uniform1i(g.GetUniformLocation(sh.progMorph, "uMatte"), 0);
                        g.Uniform2f(g.GetUniformLocation(sh.progMorph, "uTexel"),
                                    1.0f / static_cast<float>(w), 1.0f / static_cast<float>(h));
                        g.Uniform1i(g.GetUniformLocation(sh.progMorph, "uRadius"), rad);
                        g.Uniform1i(g.GetUniformLocation(sh.progMorph, "uIsDilate"), isDilate);
                        sh.drawQuad(w, h);
                        // Subtle 3x3 soften (sigma=0.75) from fboMatteB -> fboMatteA via fboMatteA temp?
                        // Run separable blur on fboMatteB using fboMatteA as temp, then swap result
                        sh.runGaussSep(sh.fboMatteB, sh.fboMatteA, 1, 0.75f);
                        // Copy/swap logical texture: use fboMatteB as current active
                        std::swap(sh.fboMatteA, sh.fboMatteB);
                    } else {
                        // Large radius (9..20px): run exact ellipse at 0.5x res (rad <= 10) for <0.3ms speed
                        const int hw = std::max(16, w / 2);
                        const int hh = std::max(16, h / 2);
                        const int hRad = std::max(1, std::min(10, (rad + 1) / 2));
                        if (!sh.fboHalfA.ensure(hw, hh, GL_R16F, GL_RED, GL_FLOAT)) return;
                        g.BindFramebuffer(GL_FRAMEBUFFER, sh.fboHalfA.fbo);
                        g.UseProgram(sh.progMorph);
                        g.ActiveTexture(GL_TEXTURE0);
                        g.BindTexture(GL_TEXTURE_2D, sh.fboMatteA.tex);
                        g.Uniform1i(g.GetUniformLocation(sh.progMorph, "uMatte"), 0);
                        g.Uniform2f(g.GetUniformLocation(sh.progMorph, "uTexel"),
                                    1.0f / static_cast<float>(hw), 1.0f / static_cast<float>(hh));
                        g.Uniform1i(g.GetUniformLocation(sh.progMorph, "uRadius"), hRad);
                        g.Uniform1i(g.GetUniformLocation(sh.progMorph, "uIsDilate"), isDilate);
                        sh.drawQuad(hw, hh);

                        // Upsample + 3x3 soften back into fboMatteA
                        g.BindFramebuffer(GL_FRAMEBUFFER, sh.fboMatteA.fbo);
                        g.UseProgram(sh.progGauss);
                        g.ActiveTexture(GL_TEXTURE0);
                        g.BindTexture(GL_TEXTURE_2D, sh.fboHalfA.tex);
                        g.Uniform1i(g.GetUniformLocation(sh.progGauss, "uTex"), 0);
                        g.Uniform1i(g.GetUniformLocation(sh.progGauss, "uRadius"), 1);
                        g.Uniform1f(g.GetUniformLocation(sh.progGauss, "uInvTwoSigma2"), 1.0f / (2.0f * 0.75f * 0.75f));
                        g.Uniform2f(g.GetUniformLocation(sh.progGauss, "uStep"), 1.0f / static_cast<float>(w), 0.0f);
                        sh.drawQuad(w, h);
                        sh.runGaussSep(sh.fboMatteA, sh.fboMatteB, 1, 0.75f);
                    }
                }

                // 3c. Optional Edge Feather (exact separable Gaussian blur)
                if (needFeather) {
                    const float sigma = std::max(0.3f, shape.feather * 0.5f);
                    const int rad = std::max(1, std::min(40, static_cast<int>(std::ceil(sigma * 3.0f))));
                    sh.runGaussSep(sh.fboMatteA, sh.fboMatteB, rad, sigma);
                }

                shapedTex = sh.fboMatteA.tex;
            }
        }

        // 3d. Final Compositing Pass -> dstFbo
        g.BindFramebuffer(GL_FRAMEBUFFER, dstFbo);
        g.UseProgram(sh.progComposite);
        g.ActiveTexture(GL_TEXTURE0);
        g.BindTexture(GL_TEXTURE_2D, srcTex);
        g.Uniform1i(g.GetUniformLocation(sh.progComposite, "uSrc"), 0);
        g.ActiveTexture(GL_TEXTURE1);
        g.BindTexture(GL_TEXTURE_2D, sh.rawMatteTex ? sh.rawMatteTex : srcTex);
        g.Uniform1i(g.GetUniformLocation(sh.progComposite, "uMatteTopDown"), 1);
        g.ActiveTexture(GL_TEXTURE2);
        g.BindTexture(GL_TEXTURE_2D, guideTex ? guideTex : srcTex);
        g.Uniform1i(g.GetUniformLocation(sh.progComposite, "uGuideAB"), 2);
        g.ActiveTexture(GL_TEXTURE3);
        g.BindTexture(GL_TEXTURE_2D, shapedTex ? shapedTex : srcTex);
        g.Uniform1i(g.GetUniformLocation(sh.progComposite, "uShapedMatte"), 3);

        g.Uniform1i(g.GetUniformLocation(sh.progComposite, "uUseShaped"), shapedTex ? 1 : 0);
        g.Uniform1i(g.GetUniformLocation(sh.progComposite, "uPassThrough"), passThrough ? 1 : 0);
        g.Uniform1f(g.GetUniformLocation(sh.progComposite, "uEdgeSnap"), guideTex ? snap : 0.0f);
        g.Uniform1f(g.GetUniformLocation(sh.progComposite, "uNearCut"), lo);
        g.Uniform1f(g.GetUniformLocation(sh.progComposite, "uInvSpan"), invSpan);
        g.Uniform1f(g.GetUniformLocation(sh.progComposite, "uInvGamma"), invGamma);
        g.Uniform1i(g.GetUniformLocation(sh.progComposite, "uInvert"), shape.invert ? 1 : 0);
        g.Uniform1i(g.GetUniformLocation(sh.progComposite, "uOutputMode"), outputMode);
        sh.drawQuad(w, h);
        if (g.Finish) g.Finish();
        const auto tG1 = std::chrono::steady_clock::now();

        // 3e. Readback dstFbo -> dstData
        eng.readbackFboToOfx(dstFbo, dstData, dstRowBytes, depth, w, h, flipY);
        const auto tRd1 = std::chrono::steady_clock::now();

        gpuMs = std::chrono::duration<double, std::milli>(tG1 - tG0).count();
        rdMs  = std::chrono::duration<double, std::milli>(tRd1 - tG1).count();
        stage3Ok = true;
    });

    if (!stage3Ok) return false;

    const auto tEnd = std::chrono::steady_clock::now();
    if (outTiming) {
        outTiming->upMs = std::chrono::duration<double, std::milli>(tUp1 - tUp0).count();
        outTiming->aiMs = std::chrono::duration<double, std::milli>(tAi1 - tAi0).count();
        outTiming->gpuMs = gpuMs;
        outTiming->rdMs = rdMs;
        outTiming->totalMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
        outTiming->usedGpu = true;
        outTiming->gpuName = eng.gpuName;
    }
    return true;
}

} // namespace aimask
