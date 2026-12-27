// This file defines Green's functions and their derivatives in free space
// and on ball domains for 2D and 3D Poisson and screened Poisson equations.
// These functions are used internally by the algorithms implemented in Zombie.

#pragma once

#include <zombie/core/sampling.h>
#include <zombie/core/bessel.h>

namespace zombie {

template <size_t DIM>
class KernelRegularization {
public:
    // returns regularization for the Green's function
    static float regularizationForGreensFn(float r) {
        return 1.0f;
    }

    // returns regularization for the Poisson Kernel
    static float regularizationForPoissonKernel(float r) {
        return 1.0f;
    }

    // returns regularization for both the Green's function and Poisson Kernel
    static void regularizationForGreensFnAndPoissonKernel(float r, float& regG, float& regP) {
        regG = regularizationForGreensFn(r);
        regP = regularizationForPoissonKernel(r);
    }
};

template <>
class KernelRegularization<2> {
public:
    // returns regularization for the Green's function
    static float regularizationForGreensFn(float r) {
        return 1.0f;
    }

    // returns regularization for the Poisson Kernel
    static float regularizationForPoissonKernel(float r) {
        // source: https://epubs.siam.org/doi/abs/10.1137/S0036142999362845
        return 1.0f - std::exp(-r*r);
    }

    // returns regularization for both the Green's function and Poisson Kernel
    static void regularizationForGreensFnAndPoissonKernel(float r, float& regG, float& regP) {
        regG = 1.0f;
        regP = 1.0f - std::exp(-r*r);
    }
};

template <>
class KernelRegularization<3> {
public:
    // returns regularization for the Green's function
    static float regularizationForGreensFn(float r) {
        // source: https://arxiv.org/pdf/1508.00265.pdf
        return std::erf(r);
    }

    // returns regularization for the Poisson Kernel
    static float regularizationForPoissonKernel(float r) {
        // source: https://arxiv.org/pdf/1508.00265.pdf
        static constexpr float twoOverSqrtPi = 1.12837916709551257390f;
        return std::erf(r) - twoOverSqrtPi*r*std::exp(-r*r);
    }

    // returns regularization for both the Green's function and Poisson Kernel
    static void regularizationForGreensFnAndPoissonKernel(float r, float& regG, float& regP) {
        static constexpr float twoOverSqrtPi = 1.12837916709551257390f;
        regG = std::erf(r);
        regP = regG - twoOverSqrtPi*r*std::exp(-r*r);
    }
};

template <size_t DIM>
class GreensFnFreeSpace {
public:
    // constructor
    GreensFnFreeSpace() {
        updatePole(Vector<DIM>::Zero());
    }

    // destructor
    virtual ~GreensFnFreeSpace() {}

    // updates the pole
    virtual void updatePole(const Vector<DIM>& x_, float rClamp_=1e-4f) {
        x = x_;
        rClamp = rClamp_;
    }

    // evaluates the Green's function
    virtual float evaluate(float r) const {
        return 0.0f;
    }

    // evaluates the gradient of the Green's function
    virtual Vector<DIM> gradient(float r, const Vector<DIM>& y) const {
        return Vector<DIM>::Zero();
    }

    // evaluates the Poisson Kernel (normal derivative of the Green's function)
    virtual float poissonKernel(float r, const Vector<DIM>& y, const Vector<DIM>& n) const {
        return 0.0f;
    }

    // evaluates the gradient of the Poisson Kernel
    virtual Vector<DIM> poissonKernelGradient(float r, const Vector<DIM>& y, const Vector<DIM>& n) const {
        return Vector<DIM>::Zero();
    }

    // evaluates the Green's function and its gradient simultaneously
    virtual void evaluateAndGradient(float r, const Vector<DIM>& y,
                                     float& G, Vector<DIM>& dG) const {
        G = this->evaluate(r);
        dG = this->gradient(r, y);
    }

    // evaluates the Green's function, Poisson Kernel, and their gradients simultaneously
    virtual void evaluateAll(float r, const Vector<DIM>& y, const Vector<DIM>& n,
                             float& G, float& P, Vector<DIM>& dG, Vector<DIM>& dP) const {
        G = this->evaluate(r);
        P = this->poissonKernel(r, y, n);
        dG = this->gradient(r, y);
        dP = this->poissonKernelGradient(r, y, n);
    }

    // evaluates the Green's function
    virtual float evaluate(const Vector<DIM>& y) const {
        float r = std::max(rClamp, (y - x).norm());
        return this->evaluate(r);
    }

    // evaluates the gradient of the Green's function
    virtual Vector<DIM> gradient(const Vector<DIM>& y) const {
        float r = std::max(rClamp, (y - x).norm());
        return this->gradient(r, y);
    }

    // evaluates the Poisson Kernel (normal derivative of the Green's function)
    virtual float poissonKernel(const Vector<DIM>& y, const Vector<DIM>& n) const {
        float r = std::max(rClamp, (y - x).norm());
        return this->poissonKernel(r, y, n);
    }

    // evaluates the gradient of the Poisson Kernel
    virtual Vector<DIM> poissonKernelGradient(const Vector<DIM>& y, const Vector<DIM>& n) const {
        float r = std::max(rClamp, (y - x).norm());
        return this->poissonKernelGradient(r, y, n);
    }

    // member
    Vector<DIM> x;
    float rClamp;
};

template <size_t DIM>
class HarmonicGreensFnFreeSpace: public GreensFnFreeSpace<DIM> {
public:
    // constructor
    HarmonicGreensFnFreeSpace(): GreensFnFreeSpace<DIM>() {
        std::cerr << "HarmonicGreensFnFreeSpace() not implemented for DIM: " << DIM << std::endl;
        exit(EXIT_FAILURE);
    }
};

template <>
class HarmonicGreensFnFreeSpace<2>: public GreensFnFreeSpace<2> {
public:
    // constructor
    HarmonicGreensFnFreeSpace(): GreensFnFreeSpace<2>() {}

    // evaluates the Green's function
    float evaluate(float r) const {
        return -std::log(r)/(2.0f*M_PI);
    }

    // evaluates the gradient of the Green's function
    Vector2 gradient(float r, const Vector2& y) const {
        Vector2 xy = x - y;
        float r2 = r*r;

        return -xy/(2.0f*M_PI*r2);
    }

    // evaluates the Poisson Kernel (normal derivative of the Green's function)
    float poissonKernel(float r, const Vector2& y, const Vector2& n) const {
        Vector2 xy = x - y;
        float r2 = r*r;

        return n.dot(xy)/(2.0f*M_PI*r2);
    }

    // evaluates the gradient of the Poisson Kernel
    Vector2 poissonKernelGradient(float r, const Vector2& y, const Vector2& n) const {
        Vector2 xy = x - y;
        float r2 = r*r;

        return (n - 2.0f*(n.dot(xy)/r2)*xy)/(2.0f*M_PI*r2);
    }

    // evaluates the Green's function and its gradient simultaneously from squared distance
    void evaluateAndGradientFromDist2(float r2, const Vector2& y, float& G, Vector2& dG) const {
        static constexpr float invTwoPi = static_cast<float>(1.0/(2.0*M_PI));
        static constexpr float invFourPi = static_cast<float>(1.0/(4.0*M_PI));
        Vector2 xy = x - y;
        float invTwoPiR2 = invTwoPi/r2;

        G = -std::log(r2)*invFourPi;
        dG = -xy*invTwoPiR2;
    }

    // evaluates the Green's function, Poisson Kernel, and their gradients simultaneously from squared distance
    void evaluateAllFromDist2(float r2, const Vector2& y, const Vector2& n,
                              float& G, float& P, Vector2& dG, Vector2& dP) const {
        static constexpr float invTwoPi = static_cast<float>(1.0/(2.0*M_PI));
        static constexpr float invFourPi = static_cast<float>(1.0/(4.0*M_PI));
        Vector2 xy = x - y;
        float invR2 = 1.0f/r2;
        float invTwoPiR2 = invTwoPi*invR2;
        float nDotXy = n.dot(xy);

        G = -std::log(r2)*invFourPi;
        P = nDotXy*invTwoPiR2;
        dG = -xy*invTwoPiR2;
        dP = (n - (2.0f*nDotXy*invR2)*xy)*invTwoPiR2;
    }

    // evaluates the Green's function and its gradient simultaneously
    void evaluateAndGradient(float r, const Vector2& y, float& G, Vector2& dG) const {
        static constexpr float invTwoPi = static_cast<float>(1.0/(2.0*M_PI));
        Vector2 xy = x - y;
        float invTwoPiR2 = invTwoPi/(r*r);

        G = -std::log(r)*invTwoPi;
        dG = -xy*invTwoPiR2;
    }

    // evaluates the Green's function, Poisson Kernel, and their gradients simultaneously
    void evaluateAll(float r, const Vector2& y, const Vector2& n,
                     float& G, float& P, Vector2& dG, Vector2& dP) const {
        static constexpr float invTwoPi = static_cast<float>(1.0/(2.0*M_PI));
        Vector2 xy = x - y;
        float invR2 = 1.0f/(r*r);
        float invTwoPiR2 = invTwoPi*invR2;
        float nDotXy = n.dot(xy);

        G = -std::log(r)*invTwoPi;
        P = nDotXy*invTwoPiR2;
        dG = -xy*invTwoPiR2;
        dP = (n - (2.0f*nDotXy*invR2)*xy)*invTwoPiR2;
    }
};

template <>
class HarmonicGreensFnFreeSpace<3>: public GreensFnFreeSpace<3> {
public:
    // constructor
    HarmonicGreensFnFreeSpace(): GreensFnFreeSpace<3>() {}

    // evaluates the Green's function
    float evaluate(float r) const {
        return 1.0f/(4.0f*M_PI*r);
    }

    // evaluates the gradient of the Green's function
    Vector3 gradient(float r, const Vector3& y) const {
        Vector3 xy = x - y;
        float r3 = r*r*r;

        return -xy/(4.0f*M_PI*r3);
    }

    // evaluates the Poisson Kernel (normal derivative of the Green's function)
    float poissonKernel(float r, const Vector3& y, const Vector3& n) const {
        Vector3 xy = x - y;
        float r3 = r*r*r;

        return n.dot(xy)/(4.0f*M_PI*r3);
    }

    // evaluates the gradient of the Poisson Kernel
    Vector3 poissonKernelGradient(float r, const Vector3& y, const Vector3& n) const {
        Vector3 xy = x - y;
        float r2 = r*r;
        float r3 = r*r*r;

        return (n - 3.0f*(n.dot(xy)/r2)*xy)/(4.0f*M_PI*r3);
    }

    // evaluates the Green's function and its gradient simultaneously from squared distance
    void evaluateAndGradientFromDist2(float r2, const Vector3& y, float& G, Vector3& dG) const {
        static constexpr float invFourPi = static_cast<float>(1.0/(4.0*M_PI));
        Vector3 xy = x - y;
        float r = std::sqrt(r2);
        float invR2 = 1.0f/r2;
        float invFourPiR = invFourPi*(r*invR2);
        float invFourPiR3 = invFourPiR*invR2;

        G = invFourPiR;
        dG = -xy*invFourPiR3;
    }

    // evaluates the Green's function, Poisson Kernel, and their gradients simultaneously from squared distance
    void evaluateAllFromDist2(float r2, const Vector3& y, const Vector3& n,
                              float& G, float& P, Vector3& dG, Vector3& dP) const {
        static constexpr float invFourPi = static_cast<float>(1.0/(4.0*M_PI));
        Vector3 xy = x - y;
        float r = std::sqrt(r2);
        float invR2 = 1.0f/r2;
        float invFourPiR = invFourPi*(r*invR2);
        float invFourPiR3 = invFourPiR*invR2;
        float nDotXy = n.dot(xy);

        G = invFourPiR;
        P = nDotXy*invFourPiR3;
        dG = -xy*invFourPiR3;
        dP = (n - (3.0f*nDotXy*invR2)*xy)*invFourPiR3;
    }

    // evaluates the Green's function and its gradient simultaneously
    void evaluateAndGradient(float r, const Vector3& y, float& G, Vector3& dG) const {
        static constexpr float invFourPi = static_cast<float>(1.0/(4.0*M_PI));
        Vector3 xy = x - y;
        float invR = 1.0f/r;
        float invFourPiR = invFourPi*invR;
        float invFourPiR3 = invFourPiR*(invR*invR);

        G = invFourPiR;
        dG = -xy*invFourPiR3;
    }

    // evaluates the Green's function, Poisson Kernel, and their gradients simultaneously
    void evaluateAll(float r, const Vector3& y, const Vector3& n,
                     float& G, float& P, Vector3& dG, Vector3& dP) const {
        static constexpr float invFourPi = static_cast<float>(1.0/(4.0*M_PI));
        Vector3 xy = x - y;
        float invR = 1.0f/r;
        float invR2 = invR*invR;
        float invFourPiR = invFourPi*invR;
        float invFourPiR3 = invFourPiR*invR2;
        float nDotXy = n.dot(xy);

        G = invFourPiR;
        P = nDotXy*invFourPiR3;
        dG = -xy*invFourPiR3;
        dP = (n - (3.0f*nDotXy*invR2)*xy)*invFourPiR3;
    }
};

template <size_t DIM>
class YukawaGreensFnFreeSpace: public GreensFnFreeSpace<DIM> {
public:
    // constructor
    YukawaGreensFnFreeSpace(float lambda_): GreensFnFreeSpace<DIM>() {
        std::cerr << "YukawaGreensFnFreeSpace() not implemented for DIM: " << DIM << std::endl;
        exit(EXIT_FAILURE);
    }
};

template <>
class YukawaGreensFnFreeSpace<2>: public GreensFnFreeSpace<2> {
public:
    // constructor
    YukawaGreensFnFreeSpace(float lambda_):
        GreensFnFreeSpace<2>(), sqrtLambda(std::sqrt(lambda_)) {}

    // evaluates the Green's function
    float evaluate(float r) const {
        float mur = r*sqrtLambda;
        float K0mur = bessel::bessk0(mur);

        return K0mur/(2.0f*M_PI);
    }

    // evaluates the gradient of the Green's function
    Vector2 gradient(float r, const Vector2& y) const {
        Vector2 xy = x - y;
        float mur = r*sqrtLambda;
        float K1mur = bessel::bessk1(mur);
        float Qr = sqrtLambda*K1mur;

        return -xy*Qr/(2.0f*M_PI*r);
    }

    // evaluates the Poisson Kernel (normal derivative of the Green's function)
    float poissonKernel(float r, const Vector2& y, const Vector2& n) const {
        Vector2 xy = x - y;
        float mur = r*sqrtLambda;
        float K1mur = bessel::bessk1(mur);
        float Qr = sqrtLambda*K1mur;

        return n.dot(xy)*Qr/(2.0f*M_PI*r);
    }

    // evaluates the gradient of the Poisson Kernel
    Vector2 poissonKernelGradient(float r, const Vector2& y, const Vector2& n) const {
        static constexpr float invTwoPi = static_cast<float>(1.0/(2.0*M_PI));
        Vector2 xy = x - y;
        float r2 = r*r;
        float mur = r*sqrtLambda;
        double k0, k1;
        bessel::bessk01(mur, k0, k1);
        float K0mur = static_cast<float>(k0);
        float K1mur = static_cast<float>(k1);
        float K2mur = static_cast<float>(k0 + (2.0/static_cast<double>(mur))*k1);
        float lambda = sqrtLambda*sqrtLambda;
        float Qr1 = sqrtLambda*K1mur;
        float Qr2 = 0.5f*lambda*(K0mur + K2mur);

        return (n*Qr1 - (n.dot(xy)/r2)*(Qr1 + r*Qr2)*xy)*(invTwoPi/r);
    }

    // evaluates the Green's function and its gradient simultaneously
    void evaluateAndGradient(float r, const Vector2& y, float& G, Vector2& dG) const {
        static constexpr float invTwoPi = static_cast<float>(1.0/(2.0*M_PI));
        Vector2 xy = x - y;
        float mur = r*sqrtLambda;
        double k0, k1;
        bessel::bessk01(mur, k0, k1);
        float K0mur = static_cast<float>(k0);
        float K1mur = static_cast<float>(k1);
        float Qr = sqrtLambda*K1mur;
        float invTwoPiR = invTwoPi/r;

        G = K0mur*invTwoPi;
        dG = -xy*(Qr*invTwoPiR);
    }

    // evaluates the Green's function, Poisson Kernel, and their gradients simultaneously
    void evaluateAll(float r, const Vector2& y, const Vector2& n,
                     float& G, float& P, Vector2& dG, Vector2& dP) const {
        static constexpr float invTwoPi = static_cast<float>(1.0/(2.0*M_PI));
        Vector2 xy = x - y;
        float invR = 1.0f/r;
        float invR2 = invR*invR;
        float mur = r*sqrtLambda;
        double k0, k1;
        bessel::bessk01(mur, k0, k1);
        float K0mur = static_cast<float>(k0);
        float K1mur = static_cast<float>(k1);
        float K2mur = static_cast<float>(k0 + (2.0/static_cast<double>(mur))*k1);
        float lambda = sqrtLambda*sqrtLambda;
        float Qr1 = sqrtLambda*K1mur;
        float Qr2 = 0.5f*lambda*(K0mur + K2mur);
        float invTwoPiR = invTwoPi*invR;
        float Qr1InvTwoPiR = Qr1*invTwoPiR;
        float nDotXy = n.dot(xy);

        G = K0mur*invTwoPi;
        P = nDotXy*Qr1InvTwoPiR;
        dG = -xy*Qr1InvTwoPiR;
        dP = (n*Qr1 - (nDotXy*invR2)*(Qr1 + r*Qr2)*xy)*invTwoPiR;
    }

    // members
    float sqrtLambda; // potential
};

template <>
class YukawaGreensFnFreeSpace<3>: public GreensFnFreeSpace<3> {
public:
    // constructor
    YukawaGreensFnFreeSpace(float lambda_):
        GreensFnFreeSpace<3>(), sqrtLambda(std::sqrt(lambda_)) {}

    // evaluates the Green's function
    float evaluate(float r) const {
        float mur = r*sqrtLambda;
        float expmur = std::exp(-mur);

        return expmur/(4.0f*M_PI*r);
    }

    // evaluates the gradient of the Green's function
    Vector3 gradient(float r, const Vector3& y) const {
        Vector3 xy = x - y;
        float r2 = r*r;
        float mur = r*sqrtLambda;
        float expmur = std::exp(-mur);
        float Qr = sqrtLambda*expmur*(1.0f + 1.0f/mur);

        return -xy*Qr/(4.0f*M_PI*r2);
    }

    // evaluates the Poisson Kernel (normal derivative of the Green's function)
    float poissonKernel(float r, const Vector3& y, const Vector3& n) const {
        Vector3 xy = x - y;
        float r2 = r*r;
        float mur = r*sqrtLambda;
        float expmur = std::exp(-mur);
        float Qr = sqrtLambda*expmur*(1.0f + 1.0f/mur);

        return n.dot(xy)*Qr/(4.0f*M_PI*r2);
    }

    // evaluates the gradient of the Poisson Kernel
    Vector3 poissonKernelGradient(float r, const Vector3& y, const Vector3& n) const {
        Vector3 xy = x - y;
        float r2 = r*r;
        float mur = r*sqrtLambda;
        float expmur = std::exp(-mur);
        float Qr1 = sqrtLambda*expmur*(1.0f + 1.0f/mur);
        float Qr2 = sqrtLambda*expmur/mur;

        return (n*Qr1 - (n.dot(xy)/r2)*(2.0f*Qr1 + Qr2)*xy)/(4.0f*M_PI*r2);
    }

    // evaluates the Green's function and its gradient simultaneously
    void evaluateAndGradient(float r, const Vector3& y, float& G, Vector3& dG) const {
        static constexpr float invFourPi = static_cast<float>(1.0/(4.0*M_PI));
        Vector3 xy = x - y;
        float invR = 1.0f/r;
        float mur = r*sqrtLambda;
        float expmur = std::exp(-mur);
        float invFourPiR = invFourPi*invR;
        float Qr = sqrtLambda*expmur + expmur*invR;

        G = expmur*invFourPiR;
        dG = -xy*(Qr*invFourPiR*invR);
    }

    // evaluates the Green's function, Poisson Kernel, and their gradients simultaneously
    void evaluateAll(float r, const Vector3& y, const Vector3& n,
                     float& G, float& P, Vector3& dG, Vector3& dP) const {
        static constexpr float invFourPi = static_cast<float>(1.0/(4.0*M_PI));
        Vector3 xy = x - y;
        float invR = 1.0f/r;
        float invR2 = invR*invR;
        float mur = r*sqrtLambda;
        float expmur = std::exp(-mur);
        float invFourPiR = invFourPi*invR;
        float invFourPiR2 = invFourPiR*invR;
        float Qr2 = expmur*invR;
        float Qr1 = sqrtLambda*expmur + Qr2;
        float Qr1InvFourPiR2 = Qr1*invFourPiR2;
        float nDotXy = n.dot(xy);

        G = expmur*invFourPiR;
        P = nDotXy*Qr1InvFourPiR2;
        dG = -xy*Qr1InvFourPiR2;
        dP = (n*Qr1 - (nDotXy*invR2)*(2.0f*Qr1 + Qr2)*xy)*invFourPiR2;
    }

    // members
    float sqrtLambda; // potential
};

template <size_t DIM>
class GreensFnBall {
public:
    // constructor
    GreensFnBall() {
        updateBall(Vector<DIM>::Zero(), 0.0f);
    }

    // destructor
    virtual ~GreensFnBall() {}

    // updates the ball center and radius
    virtual void updateBall(const Vector<DIM>& c_, float R_, float rClamp_=1e-4f) {
        c = c_;
        R = R_;
        rClamp = rClamp_;
    }

    // samples a point inside the ball given the direction along which to sample the point
    virtual Vector<DIM> sampleVolume(const Vector<DIM>& dir, pcg32& rng, float& r, float& pdf) {
        return Vector<DIM>::Zero();
    }

    // samples a point inside the ball
    virtual Vector<DIM> sampleVolume(pcg32& rng, float& r, float& pdf) {
        return Vector<DIM>::Zero();
    }

    // evaluates the Green's function
    virtual float evaluate(float r) const {
        return 0.0f;
    }

    // evaluates the off-centered Green's function
    virtual float evaluate(const Vector<DIM>& x, const Vector<DIM>& y) const {
        return 0.0f;
    }

    // evaluates the norm of the Green's function
    virtual float norm() const {
        return 0.0f;
    }

    // evaluates the gradient norm of the Green's function
    virtual float gradientNorm(float r) const {
        return 0.0f;
    }

    // evaluates the gradient of the Green's function
    virtual Vector<DIM> gradient(float r, const Vector<DIM>& y) const {
        return Vector<DIM>::Zero();
    }

    // samples a point on the surface of the ball
    virtual Vector<DIM> sampleSurface(pcg32& rng, float& pdf) {
        return Vector<DIM>::Zero();
    }

    // evaluates the Poisson Kernel (normal derivative of the Green's function)
    virtual float poissonKernel() const {
        return 0.0f;
    }

    // evaluates the centered Poisson Kernel at a point y with normal n
    virtual float poissonKernel(const Vector<DIM>& y, const Vector<DIM>& n) const {
        return 0.0f;
    }

    // directly evaluates the centered Poisson Kernel at a point y over the
    // direction sampling pdf (i.e., HarmonicGreensFnFreeSpace::poissonKernel(y, n))
    virtual float directionSampledPoissonKernel(const Vector<DIM>& y) const {
        return 0.0f;
    }

    // computes the reflactance function for Robin boundary conditions
    virtual float reflectance(float r, const Vector<DIM>& dir, const Vector<DIM>& n, float robinCoeff) const {
        return 0.0f;
    }

    // evaluates the gradient of the Poisson Kernel
    virtual Vector<DIM> poissonKernelGradient(const Vector<DIM>& y) const {
        return Vector<DIM>::Zero();
    }

    // returns the probability of a random walking reaching the boundary of the ball
    virtual float potential() const {
        return 0.0f;
    }

    // members
    Vector<DIM> c; // ball center
    float R; // ball radius
    float rClamp;

protected:
    // samples a point inside the ball
    virtual Vector<DIM> rejectionSampleGreensFn(const Vector<DIM>& dir, float bound,
                                                pcg32& rng, float& r, float& pdf) {
        int iter = 0;
        float fnNorm = norm();
        do {
            float u = rng.nextFloat();
            r = rng.nextFloat()*R;
            pdf = evaluate(r)/fnNorm;
            float pdfRadius = pdf/SphereSampler<DIM>::pdfSampleSphereUniform(r);
            iter++;

            if (u < pdfRadius/bound) {
                break;
            }

        } while (iter < 1000);

        r = std::max(rClamp, r);
        if (r > R) r = R/2.0f;

        return c + r*dir;
    }
};

template <size_t DIM>
class HarmonicGreensFnBall: public GreensFnBall<DIM> {
public:
    // constructor
    HarmonicGreensFnBall(): GreensFnBall<DIM>() {
        std::cerr << "HarmonicGreensFnBall() not implemented for DIM: " << DIM << std::endl;
        exit(EXIT_FAILURE);
    }
};

template <>
class HarmonicGreensFnBall<2>: public GreensFnBall<2> {
public:
    // constructor
    HarmonicGreensFnBall(): GreensFnBall<2>() {}

    // samples a point inside the ball given the direction along which to sample the point
    Vector2 sampleVolume(const Vector2& dir, pcg32& rng, float& r, float& pdf) {
        // sample radius r from pdf 4.0 * r * ln(R / r) / R^2
        float u1 = rng.nextFloat();
        float u2 = rng.nextFloat();
        r = R*std::sqrt(u1*u2);
        r = std::max(rClamp, r);
        if (r > R) r = R/2.0f;
        pdf = evaluate(r)/norm();

        return c + r*dir;
    }

    // samples a point inside the ball
    Vector2 sampleVolume(pcg32& rng, float& r, float& pdf) {
        return sampleVolume(SphereSampler<2>::sampleUnitSphereUniform(rng), rng, r, pdf);
    }

    // evaluates the Green's function
    float evaluate(float r) const {
        return std::log(R/r)/(2.0f*M_PI);
    }

    // evaluates the off-centered Green's function
    float evaluate(const Vector2& x, const Vector2& y) const {
        float r = std::max(rClamp, (y - x).norm());
        return (std::log(R*R - (x - c).dot(y - c)) - std::log(R*r))/(2.0f*M_PI);
    }

    // evaluates the norm of the Green's function
    float norm() const {
        return R*R/4.0f;
    }

    // evaluates the gradient norm of the Green's function
    float gradientNorm(float r) const {
        float r2 = r*r;
        return (1.0f/r2 - 1.0f/(R*R))/(2.0f*M_PI);
    }

    // evaluates the gradient of the Green's function
    Vector2 gradient(float r, const Vector2& y) const {
        Vector2 d = y - c;
        return d*gradientNorm(r);
    }

    // samples a point on the surface of the ball
    Vector2 sampleSurface(pcg32& rng, float& pdf) {
        Vector2 y = c + SphereSampler<2>::sampleUnitSphereUniform(rng)*R;
        pdf = 1.0f/(2.0f*M_PI);

        return y;
    }

    // evaluates the Poisson Kernel (normal derivative of the Green's function)
    float poissonKernel() const {
        return 1.0f/(2.0f*M_PI);
    }

    // evaluates the centered Poisson Kernel at a point y with normal n
    float poissonKernel(const Vector2& y, const Vector2& n) const {
        Vector2 xy = y - c;
        float xyNorm = xy.norm();
        float r = std::max(rClamp, xyNorm);
        xy /= xyNorm;

        return n.dot(xy)/(2.0f*M_PI*r);
    }

    // directly evaluates the centered Poisson Kernel at a point y over the
    // direction sampling pdf (i.e., HarmonicGreensFnFreeSpace::poissonKernel(y, n))
    float directionSampledPoissonKernel(const Vector2& y) const {
        return 1.0f;
    }

    // computes the reflactance function for Robin boundary conditions
    float reflectance(float r, const Vector2& dir, const Vector2& n, float robinCoeff) const {
        if (std::fabs(robinCoeff) > 0.0f) {
            float P = n.dot(dir)/r;
            float G = std::log(R/r);
            return 1.0f - robinCoeff*G/P;
        }

        return 1.0f;
    }

    // evaluates the gradient of the Poisson Kernel
    Vector2 poissonKernelGradient(const Vector2& y) const {
        Vector2 d = y - c;

        return 2.0f*d/(2.0f*M_PI*R*R);
    }

    // returns the probability of a random walking reaching the boundary of the ball
    float potential() const {
        return 2.0f*M_PI*poissonKernel();
    }
};

template <>
class HarmonicGreensFnBall<3>: public GreensFnBall<3> {
public:
    // constructor
    HarmonicGreensFnBall(): GreensFnBall<3>() {}

    // samples a point inside the ball given the direction along which to sample the point
    Vector3 sampleVolume(const Vector3& dir, pcg32& rng, float& r, float& pdf) {
        // sample radius r from pdf 6.0f * r * (R - r) / R^3 using Ulrich's polar method
        float u1 = rng.nextFloat();
        float u2 = rng.nextFloat();
        float u3 = rng.nextFloat();
        float uMedian = std::max(std::min(u1, u2), std::min(std::max(u1, u2), u3));
        r = R*uMedian;
        r = std::max(rClamp, r);
        if (r > R) r = R/2.0f;
        pdf = evaluate(r)/norm();

        return c + r*dir;
    }

    // samples a point inside the ball
    Vector3 sampleVolume(pcg32& rng, float& r, float& pdf) {
        return sampleVolume(SphereSampler<3>::sampleUnitSphereUniform(rng), rng, r, pdf);
    }

    // evaluates the Green's function
    float evaluate(float r) const {
        return (1.0f/r - 1.0f/R)/(4.0f*M_PI);
    }

    // evaluates the off-centered Green's function
    float evaluate(const Vector3& x, const Vector3& y) const {
        float r = std::max(rClamp, (y - x).norm());
        return (1.0f/r - R/(R*R - (x - c).dot(y - c)))/(4.0f*M_PI);
    }

    // evaluates the norm of the Green's function
    float norm() const {
        return R*R/6.0f;
    }

    // evaluates the gradient norm of the Green's function
    float gradientNorm(float r) const {
        float r3 = r*r*r;
        return (1.0f/r3 - 1.0f/(R*R*R))/(4.0f*M_PI);
    }

    // evaluates the gradient of the Green's function
    Vector3 gradient(float r, const Vector3& y) const {
        Vector3 d = y - c;
        return d*gradientNorm(r);
    }

    // samples a point on the surface of the ball
    Vector3 sampleSurface(pcg32& rng, float& pdf) {
        Vector3 y = c + SphereSampler<3>::sampleUnitSphereUniform(rng)*R;
        pdf = 1.0f/(4.0f*M_PI);

        return y;
    }

    // evaluates the Poisson Kernel (normal derivative of the Green's function)
    float poissonKernel() const {
        return 1.0f/(4.0f*M_PI);
    }

    // evaluates the centered Poisson Kernel at a point y with normal n
    float poissonKernel(const Vector3& y, const Vector3& n) const {
        Vector3 xy = y - c;
        float xyNorm = xy.norm();
        float r = std::max(rClamp, xyNorm);
        float r2 = r*r;
        xy /= xyNorm;

        return n.dot(xy)/(4.0f*M_PI*r2);
    }

    // directly evaluates the centered Poisson Kernel at a point y over the
    // direction sampling pdf (i.e., HarmonicGreensFnFreeSpace::poissonKernel(y, n))
    float directionSampledPoissonKernel(const Vector3& y) const {
        return 1.0f;
    }

    // computes the reflactance function for Robin boundary conditions
    float reflectance(float r, const Vector3& dir, const Vector3& n, float robinCoeff) const {
        if (std::fabs(robinCoeff) > 0.0f) {
            float r2 = r*r;
            float P = n.dot(dir)/r2;
            float G = 1.0f/r - 1.0f/R;
            return 1.0f - robinCoeff*G/P;
        }

        return 1.0f;
    }

    // evaluates the gradient of the Poisson Kernel
    Vector3 poissonKernelGradient(const Vector3& y) const {
        Vector3 d = y - c;

        return 3.0f*d/(4.0f*M_PI*R*R);
    }

    // returns the probability of a random walking reaching the boundary of the ball
    float potential() const {
        return 4.0f*M_PI*poissonKernel();
    }
};

template <size_t DIM>
class YukawaGreensFnBall: public GreensFnBall<DIM> {
public:
    // constructor
    YukawaGreensFnBall(float lambda_): GreensFnBall<DIM>() {
        std::cerr << "YukawaGreensFnBall() not implemented for DIM: " << DIM << std::endl;
        exit(EXIT_FAILURE);
    }
};

template <>
class YukawaGreensFnBall<2>: public GreensFnBall<2> {
public:
    // constructor
    YukawaGreensFnBall(float lambda_):
        GreensFnBall<2>(), sqrtLambda(std::sqrt(lambda_)) {}

    // updates the ball center and radius
    void updateBall(const Vector2& c_, float R_, float rClamp_=1e-4f) {
        GreensFnBall<2>::updateBall(c_, R_, rClamp_);
        muR = R*sqrtLambda;
        K0muR = bessel::bessk0(muR);
        I0muR = bessel::bessi0(muR);
        K1muR = bessel::bessk1(muR);
        I1muR = bessel::bessi1(muR);
    }

    // samples a point inside the ball given the direction along which to sample the point
    Vector2 sampleVolume(const Vector2& dir, pcg32& rng, float& r, float& pdf) {
        // TODO: can probably do better
        // rejection sample radius r from pdf r * λ * (K_0(r√λ) * I_0(R√λ) - I_0(r√λ) * K_0(R√λ)) / (I_0(R√λ) - 1)
        float lambda = sqrtLambda*sqrtLambda;
        float bound = R <= lambda ?
                      std::max(std::max(2.2f/R, 2.2f/lambda), std::max(0.6f*std::sqrt(R), 0.6f*sqrtLambda)) :
                      std::max(std::min(2.2f/R, 2.2f/lambda), std::min(0.6f*std::sqrt(R), 0.6f*sqrtLambda));

        return GreensFnBall<2>::rejectionSampleGreensFn(dir, bound, rng, r, pdf);
    }

    // samples a point inside the ball
    Vector2 sampleVolume(pcg32& rng, float& r, float& pdf) {
        return sampleVolume(SphereSampler<2>::sampleUnitSphereUniform(rng), rng, r, pdf);
    }

    // evaluates the Green's function
    float evaluate(float r) const {
        float mur = r*sqrtLambda;
        float K0mur = bessel::bessk0(mur);
        float I0mur = bessel::bessi0(mur);

        return (K0mur - I0mur*K0muR/I0muR)/(2.0f*M_PI);
    }

    // evaluates the off-centered Green's function
    float evaluate(const Vector2& x, const Vector2& y) const {
        // NOTE: this is an approximation of the infinite series expression,
        // except when x coincides with c
        float r1 = std::max(rClamp, (y - x).norm());
        float r2 = (R*R - (x - c).dot(y - c))/R;
        float mur1 = r1*sqrtLambda;
        float mur2 = r2*sqrtLambda;
        float K0mur1 = bessel::bessk0(mur1);
        float K0mur2 = bessel::bessk0(mur2);
        float I0mur1 = bessel::bessi0(mur1);
        float I0mur2 = bessel::bessi0(mur2);
        float Q1 = K0mur1 - I0mur1*K0muR/I0muR;
        float Q2 = K0mur2 - I0mur2*K0muR/I0muR;

        return (Q1 - Q2)/(2.0f*M_PI);
    }

    // evaluates the norm of the Green's function
    float norm() const {
        float lambda = sqrtLambda*sqrtLambda;
        return (1.0f - 2.0f*M_PI*poissonKernel())/lambda;
    }

    // evaluates the gradient norm of the Green's function
    float gradientNorm(float r) const {
        float mur = r*sqrtLambda;
        float K1mur = bessel::bessk1(mur);
        float I1mur = bessel::bessi1(mur);
        float Qr = sqrtLambda*(K1mur - I1mur*K1muR/I1muR);

        return Qr/(2.0f*M_PI*r);
    }

    // evaluates the gradient of the Green's function
    Vector2 gradient(float r, const Vector2& y) const {
        Vector2 d = y - c;
        return d*gradientNorm(r);
    }

    // samples a point on the surface of the ball
    Vector2 sampleSurface(pcg32& rng, float& pdf) {
        Vector2 y = c + SphereSampler<2>::sampleUnitSphereUniform(rng)*R;
        pdf = 1.0f/(2.0f*M_PI);

        return y;
    }

    // evaluates the Poisson Kernel (normal derivative of the Green's function)
    float poissonKernel() const {
        return 1.0f/(2.0f*M_PI*I0muR);
    }

    // evaluates the radial dampening factor associated with the centered Poisson Kernel
    float poissonKernelDampeningFactor(float r) const {
        float mur = r*sqrtLambda;
        float K1mur = bessel::bessk1(mur);
        float I1mur = bessel::bessi1(mur);
        float Q = K1mur + I1mur*K0muR/I0muR;

        return mur*Q;
    }

    // evaluates the centered Poisson Kernel at a point y with normal n
    float poissonKernel(const Vector2& y, const Vector2& n) const {
        Vector2 xy = y - c;
        float xyNorm = xy.norm();
        float r = std::max(rClamp, xyNorm);
        xy /= xyNorm;

        return poissonKernelDampeningFactor(r)*n.dot(xy)/(2.0f*M_PI*r);
    }

    // directly evaluates the centered Poisson Kernel at a point y over the
    // direction sampling pdf (i.e., HarmonicGreensFnFreeSpace::poissonKernel(y, n))
    float directionSampledPoissonKernel(const Vector2& y) const {
        float r = std::max(rClamp, (y - c).norm());
        return poissonKernelDampeningFactor(r);
    }

    // computes the reflactance function for Robin boundary conditions
    float reflectance(float r, const Vector2& dir, const Vector2& n, float robinCoeff) const {
        float Q = poissonKernelDampeningFactor(r);
        if (std::fabs(robinCoeff) > 0.0f) {
            float P = n.dot(dir)/r;
            float mur = r*sqrtLambda;
            float K0mur = bessel::bessk0(mur);
            float I0mur = bessel::bessi0(mur);
            float G = K0mur - I0mur*K0muR/I0muR;

            return Q - robinCoeff*G/P;
        }

        return Q;
    }

    // evaluates the gradient of the Poisson Kernel
    Vector2 poissonKernelGradient(const Vector2& y) const {
        Vector2 d = y - c;
        float QR = sqrtLambda/(R*I1muR);

        return d*QR/(2.0f*M_PI);
    }

    // returns the probability of a random walking reaching the boundary of the ball
    float potential() const {
        return 2.0f*M_PI*poissonKernel();
    }

protected:
    // members
    float sqrtLambda; // potential
    float muR, K0muR, I0muR, K1muR, I1muR;
};

template <>
class YukawaGreensFnBall<3>: public GreensFnBall<3> {
public:
    // constructor
    YukawaGreensFnBall(float lambda_):
        GreensFnBall<3>(), sqrtLambda(std::sqrt(lambda_)) {}

    // updates the ball center and radius
    void updateBall(const Vector3& c_, float R_, float rClamp_=1e-4f) {
        GreensFnBall<3>::updateBall(c_, R_, rClamp_);
        muR = R*sqrtLambda;
        expmuR = std::exp(-muR);
        float exp2muR = expmuR*expmuR;
        float coshmuR = (1.0f + exp2muR)/(2.0f*expmuR);
        sinhmuR = (1.0f - exp2muR)/(2.0f*expmuR);
        K32muR = expmuR*(1.0f + 1.0f/muR);
        I32muR = coshmuR - sinhmuR/muR;
    }

    // samples a point inside the ball given the direction along which to sample the point
    Vector3 sampleVolume(const Vector3& dir, pcg32& rng, float& r, float& pdf) {
        // TODO: can probably do better
        // rejection sample radius r from pdf r * λ * sinh((R - r)√λ) / (sinh(R√λ) - R√λ)
        float lambda = sqrtLambda*sqrtLambda;
        float bound = R <= lambda ?
                      std::max(std::max(2.0f/R, 2.0f/lambda), std::max(0.5f*std::sqrt(R), 0.5f*sqrtLambda)) :
                      std::max(std::min(2.0f/R, 2.0f/lambda), std::min(0.5f*std::sqrt(R), 0.5f*sqrtLambda));

        return GreensFnBall<3>::rejectionSampleGreensFn(dir, bound, rng, r, pdf);
    }

    // samples a point inside the ball
    Vector3 sampleVolume(pcg32& rng, float& r, float& pdf) {
        return sampleVolume(SphereSampler<3>::sampleUnitSphereUniform(rng), rng, r, pdf);
    }

    // evaluates the Green's function
    float evaluate(float r) const {
        float mur = r*sqrtLambda;
        float expmur = std::exp(-mur);
        float sinhmur = (1.0f - expmur*expmur)/(2.0f*expmur);

        return (expmur - expmuR*sinhmur/sinhmuR)/(4.0f*M_PI*r);
    }

    // evaluates the off-centered Green's function
    float evaluate(const Vector3& x, const Vector3& y) const {
        // NOTE: this is an approximation of the infinite series expression,
        // except when x coincides with c
        float r1 = std::max(rClamp, (y - x).norm());
        float r2 = (R*R - (x - c).dot(y - c))/R;
        float mur1 = r1*sqrtLambda;
        float mur2 = r2*sqrtLambda;
        float expmur1 = std::exp(-mur1);
        float expmur2 = std::exp(-mur2);
        float sinhmur1 = (1.0f - expmur1*expmur1)/(2.0f*expmur1);
        float sinhmur2 = (1.0f - expmur2*expmur2)/(2.0f*expmur2);
        float Q1 = (expmur1 - expmuR*sinhmur1/sinhmuR)/r1;
        float Q2 = (expmur2 - expmuR*sinhmur2/sinhmuR)/r2;

        return (Q1 - Q2)/(4.0f*M_PI);
    }

    // evaluates the norm of the Green's function
    float norm() const {
        float lambda = sqrtLambda*sqrtLambda;
        return (1.0f - 4.0f*M_PI*poissonKernel())/lambda;
    }

    // evaluates the gradient norm of the Green's function
    float gradientNorm(float r) const {
        float r2 = r*r;
        float mur = r*sqrtLambda;
        float expmur = std::exp(-mur);
        float exp2mur = expmur*expmur;
        float coshmur = (1.0f + exp2mur)/(2.0f*expmur);
        float sinhmur = (1.0f - exp2mur)/(2.0f*expmur);
        float K32mur = expmur*(1.0f + 1.0f/mur);
        float I32mur = coshmur - sinhmur/mur;
        float Qr = sqrtLambda*(K32mur - I32mur*K32muR/I32muR);

        return Qr/(4.0f*M_PI*r2);
    }

    // evaluates the gradient of the Green's function
    Vector3 gradient(float r, const Vector3& y) const {
        Vector3 d = y - c;
        return d*gradientNorm(r);
    }

    // samples a point on the surface of the ball
    Vector3 sampleSurface(pcg32& rng, float& pdf) {
        Vector3 y = c + SphereSampler<3>::sampleUnitSphereUniform(rng)*R;
        pdf = 1.0f/(4.0f*M_PI);

        return y;
    }

    // evaluates the Poisson Kernel (normal derivative of the Green's function)
    float poissonKernel() const {
        return muR/(4.0f*M_PI*sinhmuR);
    }

    // evaluates the radial dampening factor associated with the centered Poisson Kernel
    float poissonKernelDampeningFactor(float r) const {
        float mur = r*sqrtLambda;
        float expmur = std::exp(-mur);
        float exp2mur = expmur*expmur;
        float coshmur = (1.0f + exp2mur)/(2.0f*expmur);
        float sinhmur = (1.0f - exp2mur)/(2.0f*expmur);
        float K32mur = expmur*(1.0f + 1.0f/mur);
        float I32mur = coshmur - sinhmur/mur;
        float Q = K32mur + I32mur*expmuR/sinhmuR;

        return mur*Q;
    }

    // evaluates the centered Poisson Kernel at a point y with normal n
    float poissonKernel(const Vector3& y, const Vector3& n) const {
        Vector3 xy = y - c;
        float xyNorm = xy.norm();
        float r = std::max(rClamp, xyNorm);
        float r2 = r*r;
        xy /= xyNorm;

        return poissonKernelDampeningFactor(r)*n.dot(xy)/(4.0f*M_PI*r2);
    }

    // directly evaluates the centered Poisson Kernel at a point y over the
    // direction sampling pdf (i.e., HarmonicGreensFnFreeSpace::poissonKernel(y, n))
    float directionSampledPoissonKernel(const Vector3& y) const {
        float r = std::max(rClamp, (y - c).norm());
        return poissonKernelDampeningFactor(r);
    }

    // computes the reflactance function for Robin boundary conditions
    float reflectance(float r, const Vector3& dir, const Vector3& n, float robinCoeff) const {
        float Q = poissonKernelDampeningFactor(r);
        if (std::fabs(robinCoeff) > 0.0f) {
            float r2 = r*r;
            float P = n.dot(dir)/r2;
            float mur = r*sqrtLambda;
            float expmur = std::exp(-mur);
            float sinhmur = (1.0f - expmur*expmur)/(2.0f*expmur);
            float G = (expmur - expmuR*sinhmur/sinhmuR)/r;

            return Q - robinCoeff*G/P;
        }

        return Q;
    }

    // evaluates the gradient of the Poisson Kernel
    Vector3 poissonKernelGradient(const Vector3& y) const {
        Vector3 d = y - c;
        float lambda = sqrtLambda*sqrtLambda;
        float QR = lambda/I32muR;

        return d*QR/(4.0f*M_PI);
    }

    // returns the probability of a random walking reaching the boundary of the ball
    float potential() const {
        return 4.0f*M_PI*poissonKernel();
    }

protected:
    // members
    float sqrtLambda; // potential
    float muR, expmuR, sinhmuR, K32muR, I32muR;
};

} // zombie
