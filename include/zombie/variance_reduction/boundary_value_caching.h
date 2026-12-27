// This file implements the Boundary Value Caching algorithm for reducing variance
// of the walk-on-spheres and walk-on-stars estimators at a set of user-selected
// evaluation points via sample caching and reuse.
//
// Resources:
// - Boundary Value Caching for Walk on Spheres [2023]

#pragma once

#include <zombie/point_estimation/walk_on_stars.h>
#include <zombie/variance_reduction/boundary_samplers.h>
#include <zombie/variance_reduction/domain_samplers.h>

namespace zombie {

namespace bvc {

template <typename T, size_t DIM>
struct EvaluationPoint {
    // constructor
    EvaluationPoint(const Vector<DIM>& pt_,
                    const Vector<DIM>& normal_,
                    SampleType type_,
                    float distToAbsorbingBoundary_,
                    float distToReflectingBoundary_);

    // returns estimated solution
    T getEstimatedSolution() const;

    // returns estimated gradient
    void getEstimatedGradient(std::vector<T>& gradient) const;

    // returns estimated gradient for specified channel
    T getEstimatedGradient(int channel) const;

    // resets statistics
    void reset();

    // members
    Vector<DIM> pt;
    Vector<DIM> normal;
    SampleType type;
    float distToAbsorbingBoundary;
    float distToReflectingBoundary;

protected:
    // members
    SampleStatistics<T, DIM> absorbingBoundaryStatistics;
    SampleStatistics<T, DIM> absorbingBoundaryNormalAlignedStatistics;
    SampleStatistics<T, DIM> reflectingBoundaryStatistics;
    SampleStatistics<T, DIM> reflectingBoundaryNormalAlignedStatistics;
    SampleStatistics<T, DIM> sourceStatistics;

    template <typename A, size_t B>
    friend class BoundaryValueCaching;
};

template <typename T, size_t DIM>
class BoundaryValueCaching {
public:
    // constructor
    BoundaryValueCaching(const GeometricQueries<DIM>& queries_,
                         const WalkOnStars<T, DIM>& walkOnStars_);

    // solves the given PDE at the provided sample points
    void computeBoundaryEstimates(const PDE<T, DIM>& pde,
                                  const WalkSettings& walkSettings,
                                  int nWalksForSolutionEstimates,
                                  int nWalksForGradientEstimates,
                                  float robinCoeffCutoffForNormalDerivative,
                                  std::vector<SamplePoint<T, DIM>>& samplePts,
                                  bool useFiniteDifferences=false,
                                  bool runSingleThreaded=false,
                                  std::function<void(int,int)> reportProgress={}) const;

    // sets the source value at the provided sample points
    void setSourceValues(const PDE<T, DIM>& pde,
                         std::vector<SamplePoint<T, DIM>>& samplePts,
                         bool runSingleThreaded=false) const;

    // splats sample pt data to the input evaluation pt
    void splat(const PDE<T, DIM>& pde,
               const SamplePoint<T, DIM>& samplePt,
               float radiusClamp,
               float kernelRegularization,
               float robinCoeffCutoffForNormalDerivative,
               float cutoffDistToAbsorbingBoundary,
               float cutoffDistToReflectingBoundary,
               EvaluationPoint<T, DIM>& evalPt) const;

    // splats sample pt data to the input evaluation pt
    void splat(const PDE<T, DIM>& pde,
               const std::vector<SamplePoint<T, DIM>>& samplePts,
               float radiusClamp,
               float kernelRegularization,
               float robinCoeffCutoffForNormalDerivative,
               float cutoffDistToAbsorbingBoundary,
               float cutoffDistToReflectingBoundary,
               EvaluationPoint<T, DIM>& evalPt) const;

    // splats sample pt data to the input evaluation pts
    void splat(const PDE<T, DIM>& pde,
               const SamplePoint<T, DIM>& samplePt,
               float radiusClamp,
               float kernelRegularization,
               float robinCoeffCutoffForNormalDerivative,
               float cutoffDistToAbsorbingBoundary,
               float cutoffDistToReflectingBoundary,
               std::vector<EvaluationPoint<T, DIM>>& evalPts,
               bool runSingleThreaded=false) const;

    // splats sample pt data to the input evaluation pts
    void splat(const PDE<T, DIM>& pde,
               const std::vector<SamplePoint<T, DIM>>& samplePts,
               float radiusClamp,
               float kernelRegularization,
               float robinCoeffCutoffForNormalDerivative,
               float cutoffDistToAbsorbingBoundary,
               float cutoffDistToReflectingBoundary,
               std::vector<EvaluationPoint<T, DIM>>& evalPts,
               std::function<void(int, int)> reportProgress={}) const;

    // estimates the solution at the input evaluation pt near the boundary
    void estimateSolutionNearBoundary(const PDE<T, DIM>& pde,
                                      const WalkSettings& walkSettings,
                                      bool useDistanceToAbsorbingBoundary,
                                      float cutoffDistToBoundary, int nWalks,
                                      EvaluationPoint<T, DIM>& evalPt) const;

    // estimates the solution at the input evaluation pts near the boundary
    void estimateSolutionNearBoundary(const PDE<T, DIM>& pde,
                                      const WalkSettings& walkSettings,
                                      bool useDistanceToAbsorbingBoundary,
                                      float cutoffDistToBoundary, int nWalks,
                                      std::vector<EvaluationPoint<T, DIM>>& evalPts,
                                      bool runSingleThreaded=false) const;

protected:
    // sets estimation data for each sample point to compute boundary estimates
    void setEstimationData(const PDE<T, DIM>& pde,
                           const WalkSettings& walkSettings,
                           int nWalksForSolutionEstimates,
                           int nWalksForGradientEstimates,
                           float robinCoeffCutoffForNormalDerivative,
                           bool useFiniteDifferences,
                           std::vector<int>& nWalks,
                           std::vector<SamplePoint<T, DIM>>& samplePts) const;

    // sets the estimated boundary data for each sample point
    void setEstimatedBoundaryData(const PDE<T, DIM>& pde,
                                  const WalkSettings& walkSettings,
                                  float robinCoeffCutoffForNormalDerivative,
                                  bool useFiniteDifferences,
                                  std::vector<SamplePoint<T, DIM>>& samplePts,
                                  std::vector<SampleStatistics<T, DIM>>& sampleStatistics) const;

    // splats boundary sample data
    void splatBoundaryData(const SamplePoint<T, DIM>& samplePt,
                           const std::unique_ptr<GreensFnFreeSpace<DIM>>& greensFn,
                           float radiusClamp,
                           float kernelRegularization,
                           float robinCoeffCutoffForNormalDerivative,
                           EvaluationPoint<T, DIM>& evalPt) const;

    // splats source sample data
    void splatSourceData(const SamplePoint<T, DIM>& samplePt,
                         const std::unique_ptr<GreensFnFreeSpace<DIM>>& greensFn,
                         float radiusClamp,
                         float kernelRegularization,
                         EvaluationPoint<T, DIM>& evalPt) const;

    // devirtualized helpers for splatting with concrete free-space Green's functions
    template <typename GreensFn>
    void splatBoundaryDataImpl(const SamplePoint<T, DIM>& samplePt,
                               const GreensFn& greensFn,
                               float radiusClamp,
                               float kernelRegularization,
                               float invKernelRegularization,
                               float robinCoeffCutoffForNormalDerivative,
                               EvaluationPoint<T, DIM>& evalPt) const;

    template <typename GreensFn>
    void splatSourceDataImpl(const SamplePoint<T, DIM>& samplePt,
                             const GreensFn& greensFn,
                             float radiusClamp,
                             float kernelRegularization,
                             float invKernelRegularization,
                             EvaluationPoint<T, DIM>& evalPt) const;

    template <typename GreensFn>
    void splatSampleImpl(const SamplePoint<T, DIM>& samplePt,
                         const GreensFn& greensFn,
                         float radiusClamp,
                         float kernelRegularization,
                         float invKernelRegularization,
                         float robinCoeffCutoffForNormalDerivative,
                         EvaluationPoint<T, DIM>& evalPt) const;

    // members
    const GeometricQueries<DIM>& queries;
    const WalkOnStars<T, DIM>& walkOnStars;
};

template <typename T, size_t DIM>
class BoundaryValueCachingSolver {
public:
    // constructor
    BoundaryValueCachingSolver(const GeometricQueries<DIM>& queries_,
                               std::shared_ptr<BoundarySampler<T, DIM>> absorbingBoundarySampler_,
                               std::shared_ptr<BoundarySampler<T, DIM>> reflectingBoundarySampler_,
                               std::shared_ptr<DomainSampler<T, DIM>> domainSampler_);

    // generates boundary and domain samples
    void generateSamples(int absorbingBoundaryCacheSize,
                         int reflectingBoundaryCacheSize,
                         int domainCacheSize,
                         float normalOffsetForAbsorbingBoundary,
                         float normalOffsetForReflectingBoundary,
                         bool solveDoubleSided);

    // computes sample estimates on the boundary
    void computeSampleEstimates(const PDE<T, DIM>& pde,
                                const WalkSettings& walkSettings,
                                int nWalksForSolutionEstimates,
                                int nWalksForGradientEstimates,
                                float robinCoeffCutoffForNormalDerivative,
                                bool useFiniteDifferences=false,
                                bool runSingleThreaded=false,
                                std::function<void(int,int)> reportProgress={});

    // splats solution and gradient estimates into the interior
    void splat(const PDE<T, DIM>& pde,
               float radiusClamp,
               float kernelRegularization,
               float robinCoeffCutoffForNormalDerivative,
               float cutoffDistToAbsorbingBoundary,
               float cutoffDistToReflectingBoundary,
               std::vector<EvaluationPoint<T, DIM>>& evalPts,
               std::function<void(int, int)> reportProgress={}) const;

    // estimates the solution at the input evaluation points near the boundary
    void estimateSolutionNearBoundary(const PDE<T, DIM>& pde,
                                      const WalkSettings& walkSettings,
                                      float cutoffDistToAbsorbingBoundary,
                                      float cutoffDistToReflectingBoundary,
                                      int nWalksForSolutionEstimates,
                                      std::vector<EvaluationPoint<T, DIM>>& evalPts,
                                      bool runSingleThreaded=false) const;

    // returns the boundary and domain cache
    const std::vector<SamplePoint<T, DIM>>& getAbsorbingBoundaryCache(bool returnBoundaryNormalAligned=false) const;
    const std::vector<SamplePoint<T, DIM>>& getReflectingBoundaryCache(bool returnBoundaryNormalAligned=false) const;
    const std::vector<SamplePoint<T, DIM>>& getDomainCache() const;

protected:
    // members
    const GeometricQueries<DIM>& queries;
    std::shared_ptr<BoundarySampler<T, DIM>> absorbingBoundarySampler;
    std::shared_ptr<BoundarySampler<T, DIM>> reflectingBoundarySampler;
    std::shared_ptr<DomainSampler<T, DIM>> domainSampler;
    WalkOnStars<T, DIM> walkOnStars;
    BoundaryValueCaching<T, DIM> boundaryValueCaching;
    std::vector<SamplePoint<T, DIM>> absorbingBoundaryCache;
    std::vector<SamplePoint<T, DIM>> absorbingBoundaryCacheNormalAligned;
    std::vector<SamplePoint<T, DIM>> reflectingBoundaryCache;
    std::vector<SamplePoint<T, DIM>> reflectingBoundaryCacheNormalAligned;
    std::vector<SamplePoint<T, DIM>> domainCache;
};

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Implementation
// FUTURE:
// - virtual boundary creation and estimation
// - bias correction/compensation
// - Barnes-Hut acceleration for splatting

template <typename T, size_t DIM>
EvaluationPoint<T, DIM>::EvaluationPoint(const Vector<DIM>& pt_,
                                         const Vector<DIM>& normal_,
                                         SampleType type_,
                                         float distToAbsorbingBoundary_,
                                         float distToReflectingBoundary_):
                                         pt(pt_), normal(normal_), type(type_),
                                         distToAbsorbingBoundary(distToAbsorbingBoundary_),
                                         distToReflectingBoundary(distToReflectingBoundary_)
{

}

template <typename T, size_t DIM>
T EvaluationPoint<T, DIM>::getEstimatedSolution() const
{
    T solution = absorbingBoundaryStatistics.getEstimatedSolution();
    solution += absorbingBoundaryNormalAlignedStatistics.getEstimatedSolution();
    solution += reflectingBoundaryStatistics.getEstimatedSolution();
    solution += reflectingBoundaryNormalAlignedStatistics.getEstimatedSolution();
    solution += sourceStatistics.getEstimatedSolution();

    return solution;
}

template <typename T, size_t DIM>
void EvaluationPoint<T, DIM>::getEstimatedGradient(std::vector<T>& gradient) const
{
    gradient.resize(DIM);
    for (int i = 0; i < DIM; i++) {
        gradient[i] = absorbingBoundaryStatistics.getEstimatedGradient()[i];
        gradient[i] += absorbingBoundaryNormalAlignedStatistics.getEstimatedGradient()[i];
        gradient[i] += reflectingBoundaryStatistics.getEstimatedGradient()[i];
        gradient[i] += reflectingBoundaryNormalAlignedStatistics.getEstimatedGradient()[i];
        gradient[i] += sourceStatistics.getEstimatedGradient()[i];
    }
}

template <typename T, size_t DIM>
T EvaluationPoint<T, DIM>::getEstimatedGradient(int channel) const
{
    T gradient = absorbingBoundaryStatistics.getEstimatedGradient()[channel];
    gradient += absorbingBoundaryNormalAlignedStatistics.getEstimatedGradient()[channel];
    gradient += reflectingBoundaryStatistics.getEstimatedGradient()[channel];
    gradient += reflectingBoundaryNormalAlignedStatistics.getEstimatedGradient()[channel];
    gradient += sourceStatistics.getEstimatedGradient()[channel];

    return gradient;
}

template <typename T, size_t DIM>
void EvaluationPoint<T, DIM>::reset()
{
    absorbingBoundaryStatistics.reset();
    absorbingBoundaryNormalAlignedStatistics.reset();
    reflectingBoundaryStatistics.reset();
    reflectingBoundaryNormalAlignedStatistics.reset();
    sourceStatistics.reset();
}

template <typename T, size_t DIM>
BoundaryValueCaching<T, DIM>::BoundaryValueCaching(const GeometricQueries<DIM>& queries_,
                                                   const WalkOnStars<T, DIM>& walkOnStars_):
                                                   queries(queries_), walkOnStars(walkOnStars_)
{
    // do nothing
}

template <typename T, size_t DIM>
void BoundaryValueCaching<T, DIM>::computeBoundaryEstimates(const PDE<T, DIM>& pde,
                                                            const WalkSettings& walkSettings,
                                                            int nWalksForSolutionEstimates,
                                                            int nWalksForGradientEstimates,
                                                            float robinCoeffCutoffForNormalDerivative,
                                                            std::vector<SamplePoint<T, DIM>>& samplePts,
                                                            bool useFiniteDifferences,
                                                            bool runSingleThreaded,
                                                            std::function<void(int,int)> reportProgress) const
{
    // initialize estimation quantities
    std::vector<int> nWalks;
    setEstimationData(pde, walkSettings, nWalksForSolutionEstimates,
                      nWalksForGradientEstimates, robinCoeffCutoffForNormalDerivative,
                      useFiniteDifferences, nWalks, samplePts);

    // compute estimates
    std::vector<SampleStatistics<T, DIM>> sampleStatistics(samplePts.size());
    walkOnStars.solve(pde, walkSettings, nWalks, samplePts, sampleStatistics,
                      runSingleThreaded, reportProgress);

    // set estimated boundary data
    setEstimatedBoundaryData(pde, walkSettings, robinCoeffCutoffForNormalDerivative,
                             useFiniteDifferences, samplePts, sampleStatistics);
}

template <typename T, size_t DIM>
void BoundaryValueCaching<T, DIM>::setSourceValues(const PDE<T, DIM>& pde,
                                                   std::vector<SamplePoint<T, DIM>>& samplePts,
                                                   bool runSingleThreaded) const
{
    int nSamplePoints = (int)samplePts.size();
    if (runSingleThreaded) {
        for (int i = 0; i < nSamplePoints; i++) {
            samplePts[i].contribution = pde.source(samplePts[i].pt);
            samplePts[i].estimationQuantity = EstimationQuantity::Skip;
        }

    } else {
        auto run = [&](const tbb::blocked_range<int>& range) {
            for (int i = range.begin(); i < range.end(); ++i) {
                samplePts[i].contribution = pde.source(samplePts[i].pt);
                samplePts[i].estimationQuantity = EstimationQuantity::Skip;
            }
        };

        tbb::blocked_range<int> range(0, nSamplePoints);
        tbb::parallel_for(range, run);
    }
}

template <typename T, size_t DIM>
void BoundaryValueCaching<T, DIM>::splat(const PDE<T, DIM>& pde,
                                         const SamplePoint<T, DIM>& samplePt,
                                         float radiusClamp,
                                         float kernelRegularization,
                                         float robinCoeffCutoffForNormalDerivative,
                                         float cutoffDistToAbsorbingBoundary,
                                         float cutoffDistToReflectingBoundary,
                                         EvaluationPoint<T, DIM>& evalPt) const
{
    // don't evaluate if the distance to the boundary is smaller than the cutoff distance
    if (evalPt.distToAbsorbingBoundary < cutoffDistToAbsorbingBoundary ||
        evalPt.distToReflectingBoundary < cutoffDistToReflectingBoundary) return;

    float invKernelRegularization = kernelRegularization > 0.0f ? 1.0f/kernelRegularization : 0.0f;
    if (pde.absorptionCoeff > 0.0f) {
        YukawaGreensFnFreeSpace<DIM> greensFn(pde.absorptionCoeff);
        greensFn.updatePole(evalPt.pt);
        splatSampleImpl(samplePt, greensFn, radiusClamp, kernelRegularization,
                        invKernelRegularization, robinCoeffCutoffForNormalDerivative, evalPt);

    } else {
        HarmonicGreensFnFreeSpace<DIM> greensFn;
        greensFn.updatePole(evalPt.pt);
        splatSampleImpl(samplePt, greensFn, radiusClamp, kernelRegularization,
                        invKernelRegularization, robinCoeffCutoffForNormalDerivative, evalPt);
    }
}

template <typename T, size_t DIM>
void BoundaryValueCaching<T, DIM>::splat(const PDE<T, DIM>& pde,
                                         const std::vector<SamplePoint<T, DIM>>& samplePts,
                                         float radiusClamp,
                                         float kernelRegularization,
                                         float robinCoeffCutoffForNormalDerivative,
                                         float cutoffDistToAbsorbingBoundary,
                                         float cutoffDistToReflectingBoundary,
                                         EvaluationPoint<T, DIM>& evalPt) const
{
    // don't evaluate if the distance to the boundary is smaller than the cutoff distance
    if (evalPt.distToAbsorbingBoundary < cutoffDistToAbsorbingBoundary ||
        evalPt.distToReflectingBoundary < cutoffDistToReflectingBoundary) return;

    int nSamplePoints = (int)samplePts.size();
    float invKernelRegularization = kernelRegularization > 0.0f ? 1.0f/kernelRegularization : 0.0f;
    if (pde.absorptionCoeff > 0.0f) {
        YukawaGreensFnFreeSpace<DIM> greensFn(pde.absorptionCoeff);
        greensFn.updatePole(evalPt.pt);
        for (int i = 0; i < nSamplePoints; i++) {
            splatSampleImpl(samplePts[i], greensFn, radiusClamp, kernelRegularization,
                            invKernelRegularization, robinCoeffCutoffForNormalDerivative, evalPt);
        }

    } else {
        HarmonicGreensFnFreeSpace<DIM> greensFn;
        greensFn.updatePole(evalPt.pt);
        for (int i = 0; i < nSamplePoints; i++) {
            splatSampleImpl(samplePts[i], greensFn, radiusClamp, kernelRegularization,
                            invKernelRegularization, robinCoeffCutoffForNormalDerivative, evalPt);
        }
    }
}

template <typename T, size_t DIM>
void BoundaryValueCaching<T, DIM>::splat(const PDE<T, DIM>& pde,
                                         const SamplePoint<T, DIM>& samplePt,
                                         float radiusClamp,
                                         float kernelRegularization,
                                         float robinCoeffCutoffForNormalDerivative,
                                         float cutoffDistToAbsorbingBoundary,
                                         float cutoffDistToReflectingBoundary,
                                         std::vector<EvaluationPoint<T, DIM>>& evalPts,
                                         bool runSingleThreaded) const
{
    int nEvalPoints = (int)evalPts.size();
    float invKernelRegularization = kernelRegularization > 0.0f ? 1.0f/kernelRegularization : 0.0f;
    auto runRange = [&](int begin, int end) {
        if (pde.absorptionCoeff > 0.0f) {
            YukawaGreensFnFreeSpace<DIM> greensFn(pde.absorptionCoeff);
            for (int i = begin; i < end; ++i) {
                EvaluationPoint<T, DIM>& evalPt = evalPts[i];
                if (evalPt.distToAbsorbingBoundary < cutoffDistToAbsorbingBoundary ||
                    evalPt.distToReflectingBoundary < cutoffDistToReflectingBoundary) continue;

                greensFn.updatePole(evalPt.pt);
                splatSampleImpl(samplePt, greensFn, radiusClamp, kernelRegularization,
                                invKernelRegularization, robinCoeffCutoffForNormalDerivative, evalPt);
            }

        } else {
            HarmonicGreensFnFreeSpace<DIM> greensFn;
            for (int i = begin; i < end; ++i) {
                EvaluationPoint<T, DIM>& evalPt = evalPts[i];
                if (evalPt.distToAbsorbingBoundary < cutoffDistToAbsorbingBoundary ||
                    evalPt.distToReflectingBoundary < cutoffDistToReflectingBoundary) continue;

                greensFn.updatePole(evalPt.pt);
                splatSampleImpl(samplePt, greensFn, radiusClamp, kernelRegularization,
                                invKernelRegularization, robinCoeffCutoffForNormalDerivative, evalPt);
            }
        }
    };

    if (runSingleThreaded) {
        runRange(0, nEvalPoints);

    } else {
        tbb::blocked_range<int> range(0, nEvalPoints);
        tbb::parallel_for(range, [&](const tbb::blocked_range<int>& r) {
            runRange(r.begin(), r.end());
        });
    }
}

template <typename T, size_t DIM>
void BoundaryValueCaching<T, DIM>::splat(const PDE<T, DIM>& pde,
                                         const std::vector<SamplePoint<T, DIM>>& samplePts,
                                         float radiusClamp,
                                         float kernelRegularization,
                                         float robinCoeffCutoffForNormalDerivative,
                                         float cutoffDistToAbsorbingBoundary,
                                         float cutoffDistToReflectingBoundary,
                                         std::vector<EvaluationPoint<T, DIM>>& evalPts,
                                         std::function<void(int, int)> reportProgress) const
{
    int nSamplePoints = (int)samplePts.size();
    int nEvalPoints = (int)evalPts.size();
    if (nSamplePoints == 0) return;
    if (nEvalPoints == 0) {
        if (reportProgress) reportProgress(nSamplePoints, 0);
        return;
    }

    // pre-pack sample data to strip unused SamplePoint fields and hoist 1/pdf and 1/robinCoeff
    struct PreparedSample {
        Vector<DIM> pt;
        Vector<DIM> normal;
        T solutionOverPdf;
        T normalDerivativeOverPdf;
        T contributionOverPdf;
        float robinCoeff;
        float invRobinCoeff;
        uint8_t mode;   // 0: source, 1: boundary (robin==0), 2: boundary (0<|robin|<=cutoff), 3: boundary (|robin|>cutoff)
        uint8_t bucket; // 0: abs, 1: absAligned, 2: ref, 3: refAligned, 4: source
    };

    std::vector<PreparedSample> prepared(nSamplePoints);
    bool uniformMode = true;
    bool uniformBucket = true;
    uint8_t firstMode = 0;
    uint8_t firstBucket = 0;

    for (int i = 0; i < nSamplePoints; i++) {
        const SamplePoint<T, DIM>& sp = samplePts[i];
        PreparedSample& ps = prepared[i];
        ps.pt = sp.pt;
        ps.normal = sp.estimateBoundaryNormalAligned ? -sp.normal : sp.normal;
        float invPdf = 1.0f/sp.pdf;
        ps.robinCoeff = sp.robinCoeff;
        ps.invRobinCoeff = 0.0f;

        if (sp.type == SampleType::OnAbsorbingBoundary ||
            sp.type == SampleType::OnReflectingBoundary) {
            ps.solutionOverPdf = sp.solution*invPdf;
            ps.normalDerivativeOverPdf = sp.normalDerivative*invPdf;
            ps.contributionOverPdf = sp.contribution*invPdf;
            float absRobinCoeff = std::fabs(sp.robinCoeff);
            if (absRobinCoeff > robinCoeffCutoffForNormalDerivative) {
                ps.invRobinCoeff = 1.0f/sp.robinCoeff;
                ps.mode = 3;
            } else if (absRobinCoeff > 0.0f) {
                ps.mode = 2;
            } else {
                ps.mode = 1;
            }

            if (sp.estimateBoundaryNormalAligned) {
                ps.bucket = sp.type == SampleType::OnAbsorbingBoundary ? 1 : 3;
            } else {
                ps.bucket = sp.type == SampleType::OnAbsorbingBoundary ? 0 : 2;
            }

        } else {
            ps.solutionOverPdf = T(0.0f);
            ps.normalDerivativeOverPdf = T(0.0f);
            ps.contributionOverPdf = sp.contribution*invPdf;
            ps.mode = 0;
            ps.bucket = 4;
        }

        if (i == 0) {
            firstMode = ps.mode;
            firstBucket = ps.bucket;
        } else {
            if (ps.mode != firstMode) uniformMode = false;
            if (ps.bucket != firstBucket) uniformBucket = false;
        }
    }

    // precompute 1/n table to avoid per-sample float divisions during statistics updates
    int invNTableSize = nSamplePoints + 1;
    std::vector<float> invNTable(invNTableSize);
    invNTable[0] = 0.0f;
    for (int k = 1; k < invNTableSize; k++) {
        invNTable[k] = 1.0f/static_cast<float>(k);
    }

    const PreparedSample *preparedData = prepared.data();
    const float *invNData = invNTable.data();
    float radiusClampPos = radiusClamp > 0.0f ? radiusClamp : 0.0f;
    float radiusClamp2 = radiusClampPos*radiusClampPos;
    float invKernelRegularization = kernelRegularization > 0.0f ? 1.0f/kernelRegularization : 0.0f;
    bool hasKernelReg = kernelRegularization > 0.0f;

    auto getBucketStats = [](EvaluationPoint<T, DIM>& evalPt, uint8_t bucket) -> SampleStatistics<T, DIM>& {
        switch (bucket) {
            case 0: return evalPt.absorbingBoundaryStatistics;
            case 1: return evalPt.absorbingBoundaryNormalAlignedStatistics;
            case 2: return evalPt.reflectingBoundaryStatistics;
            case 3: return evalPt.reflectingBoundaryNormalAlignedStatistics;
            default: return evalPt.sourceStatistics;
        }
    };

    auto splatBatch = [&](auto makeGreensFn) {
        using GreensFn = decltype(makeGreensFn());
        constexpr bool isHarmonic = std::is_same<GreensFn, HarmonicGreensFnFreeSpace<DIM>>::value;

        auto runHomogeneousFast = [&](const GreensFn& greensFn, SampleStatistics<T, DIM>& targetStats,
                                      auto modeTag) {
            constexpr int kMode = decltype(modeTag)::value;

            SampleStatistics<T, DIM> stats = targetStats;
            int nCount = stats.getSolutionEstimateCount();
            T gradientEstimate[DIM];

            for (int i = 0; i < nSamplePoints; i++) {
                const PreparedSample& ps = preparedData[i];
                if constexpr (kMode == 0) {
                    float G;
                    Vector<DIM> dG;
                    if constexpr (isHarmonic) {
                        float r2 = std::max(radiusClamp2, (ps.pt - greensFn.x).squaredNorm());
                        greensFn.evaluateAndGradientFromDist2(r2, ps.pt, G, dG);
                    } else {
                        float r = std::max(radiusClamp, (ps.pt - greensFn.x).norm());
                        greensFn.evaluateAndGradient(r, ps.pt, G, dG);
                    }
                    if (!std::isfinite(G) || !std::isfinite(dG.squaredNorm())) continue;
                    T solutionEstimate = G*ps.contributionOverPdf;
                    for (int d = 0; d < DIM; d++) {
                        gradientEstimate[d] = dG[d]*ps.contributionOverPdf;
                    }
                    stats.addSolutionAndGradientEstimateWithInvN(solutionEstimate, gradientEstimate, invNData[++nCount]);

                } else {
                    float G, P;
                    Vector<DIM> dG, dP;
                    if constexpr (isHarmonic) {
                        float r2 = std::max(radiusClamp2, (ps.pt - greensFn.x).squaredNorm());
                        greensFn.evaluateAllFromDist2(r2, ps.pt, ps.normal, G, P, dG, dP);
                    } else {
                        float r = std::max(radiusClamp, (ps.pt - greensFn.x).norm());
                        greensFn.evaluateAll(r, ps.pt, ps.normal, G, P, dG, dP);
                    }
                    if (!std::isfinite(G) || !std::isfinite(P) ||
                        !std::isfinite(dG.squaredNorm()) || !std::isfinite(dP.squaredNorm())) continue;

                    T solutionEstimate;
                    if constexpr (kMode == 1) {
                        solutionEstimate = G*ps.normalDerivativeOverPdf - P*ps.solutionOverPdf;
                        for (int d = 0; d < DIM; d++) {
                            gradientEstimate[d] = dG[d]*ps.normalDerivativeOverPdf - dP[d]*ps.solutionOverPdf;
                        }
                    } else if constexpr (kMode == 2) {
                        solutionEstimate = G*ps.contributionOverPdf - (P + ps.robinCoeff*G)*ps.solutionOverPdf;
                        for (int d = 0; d < DIM; d++) {
                            gradientEstimate[d] = dG[d]*ps.contributionOverPdf - (dP[d] + ps.robinCoeff*dG[d])*ps.solutionOverPdf;
                        }
                    } else {
                        float pInvR = P*ps.invRobinCoeff;
                        solutionEstimate = (G + pInvR)*ps.normalDerivativeOverPdf - pInvR*ps.contributionOverPdf;
                        for (int d = 0; d < DIM; d++) {
                            float dPInvR = dP[d]*ps.invRobinCoeff;
                            gradientEstimate[d] = (dG[d] + dPInvR)*ps.normalDerivativeOverPdf - dPInvR*ps.contributionOverPdf;
                        }
                    }

                    stats.addSolutionAndGradientEstimateWithInvN(solutionEstimate, gradientEstimate, invNData[++nCount]);
                }
            }

            targetStats = stats;
        };

        auto runGeneral = [&](const GreensFn& greensFn, EvaluationPoint<T, DIM>& evalPt,
                              bool onBoundary, auto hasRegTag) {
            constexpr bool kHasReg = decltype(hasRegTag)::value;
            float solScale = onBoundary ? 2.0f : 1.0f;
            float gradScale = onBoundary ? 0.0f : 1.0f;
            T gradientEstimate[DIM];

            for (int i = 0; i < nSamplePoints; i++) {
                const PreparedSample& ps = preparedData[i];

                if (ps.mode == 0) {
                    float G;
                    Vector<DIM> dG;
                    float r = 0.0f;
                    if constexpr (isHarmonic && !kHasReg) {
                        float r2 = std::max(radiusClamp2, (ps.pt - greensFn.x).squaredNorm());
                        greensFn.evaluateAndGradientFromDist2(r2, ps.pt, G, dG);
                    } else {
                        r = std::max(radiusClamp, (ps.pt - greensFn.x).norm());
                        greensFn.evaluateAndGradient(r, ps.pt, G, dG);
                    }
                    if (!std::isfinite(G) || !std::isfinite(dG.squaredNorm())) continue;
                    if constexpr (kHasReg) {
                        G *= KernelRegularization<DIM>::regularizationForGreensFn(r*invKernelRegularization);
                    }
                    T solutionEstimate = (solScale*G)*ps.contributionOverPdf;
                    for (int d = 0; d < DIM; d++) {
                        gradientEstimate[d] = (gradScale*dG[d])*ps.contributionOverPdf;
                    }
                    evalPt.sourceStatistics.addSolutionAndGradientEstimate(
                        solutionEstimate, gradientEstimate, invNData, invNTableSize);

                } else {
                    float G, P;
                    Vector<DIM> dG, dP;
                    float r = 0.0f;
                    if constexpr (isHarmonic && !kHasReg) {
                        float r2 = std::max(radiusClamp2, (ps.pt - greensFn.x).squaredNorm());
                        greensFn.evaluateAllFromDist2(r2, ps.pt, ps.normal, G, P, dG, dP);
                    } else {
                        r = std::max(radiusClamp, (ps.pt - greensFn.x).norm());
                        greensFn.evaluateAll(r, ps.pt, ps.normal, G, P, dG, dP);
                    }
                    if (!std::isfinite(G) || !std::isfinite(P) ||
                        !std::isfinite(dG.squaredNorm()) || !std::isfinite(dP.squaredNorm())) continue;
                    if constexpr (kHasReg) {
                        float regG, regP;
                        KernelRegularization<DIM>::regularizationForGreensFnAndPoissonKernel(
                            r*invKernelRegularization, regG, regP);
                        G *= regG;
                        P *= regP;
                    }

                    T solutionEstimate;
                    if (ps.mode == 1) {
                        solutionEstimate = solScale*(G*ps.normalDerivativeOverPdf - P*ps.solutionOverPdf);
                        for (int d = 0; d < DIM; d++) {
                            gradientEstimate[d] = gradScale*(dG[d]*ps.normalDerivativeOverPdf - dP[d]*ps.solutionOverPdf);
                        }
                    } else if (ps.mode == 2) {
                        solutionEstimate = solScale*(G*ps.contributionOverPdf - (P + ps.robinCoeff*G)*ps.solutionOverPdf);
                        for (int d = 0; d < DIM; d++) {
                            gradientEstimate[d] = gradScale*(dG[d]*ps.contributionOverPdf - (dP[d] + ps.robinCoeff*dG[d])*ps.solutionOverPdf);
                        }
                    } else {
                        float pInvR = P*ps.invRobinCoeff;
                        solutionEstimate = solScale*((G + pInvR)*ps.normalDerivativeOverPdf - pInvR*ps.contributionOverPdf);
                        for (int d = 0; d < DIM; d++) {
                            float dPInvR = dP[d]*ps.invRobinCoeff;
                            gradientEstimate[d] = gradScale*((dG[d] + dPInvR)*ps.normalDerivativeOverPdf - dPInvR*ps.contributionOverPdf);
                        }
                    }

                    getBucketStats(evalPt, ps.bucket).addSolutionAndGradientEstimate(
                        solutionEstimate, gradientEstimate, invNData, invNTableSize);
                }
            }
        };

        auto run = [&](const tbb::blocked_range<int>& range) {
            auto greensFn = makeGreensFn();
            for (int j = range.begin(); j < range.end(); ++j) {
                EvaluationPoint<T, DIM>& evalPt = evalPts[j];
                if (evalPt.distToAbsorbingBoundary < cutoffDistToAbsorbingBoundary ||
                    evalPt.distToReflectingBoundary < cutoffDistToReflectingBoundary) continue;

                greensFn.updatePole(evalPt.pt);
                bool onBoundary = evalPt.type == SampleType::OnAbsorbingBoundary ||
                                  evalPt.type == SampleType::OnReflectingBoundary;

                if (uniformMode && uniformBucket && !onBoundary && !hasKernelReg) {
                    SampleStatistics<T, DIM>& targetStats = getBucketStats(evalPt, firstBucket);
                    bool fastInvN = targetStats.getSolutionEstimateCount() == targetStats.getGradientEstimateCount() &&
                                    targetStats.getSolutionEstimateCount() + nSamplePoints < invNTableSize;
                    if (fastInvN) {
                        if (firstMode == 1) {
                            runHomogeneousFast(greensFn, targetStats, std::integral_constant<int, 1>{});
                        } else if (firstMode == 0) {
                            runHomogeneousFast(greensFn, targetStats, std::integral_constant<int, 0>{});
                        } else if (firstMode == 2) {
                            runHomogeneousFast(greensFn, targetStats, std::integral_constant<int, 2>{});
                        } else {
                            runHomogeneousFast(greensFn, targetStats, std::integral_constant<int, 3>{});
                        }
                    } else {
                        runGeneral(greensFn, evalPt, onBoundary, std::false_type{});
                    }

                } else if (!hasKernelReg) {
                    runGeneral(greensFn, evalPt, onBoundary, std::false_type{});

                } else {
                    runGeneral(greensFn, evalPt, onBoundary, std::true_type{});
                }
            }

            if (reportProgress) {
                int workBegin = (int)(((int64_t)range.begin()*nSamplePoints)/nEvalPoints);
                int workEnd = (int)(((int64_t)range.end()*nSamplePoints)/nEvalPoints);
                int workCompleted = workEnd - workBegin;
                if (workCompleted > 0) {
                    int tbb_thread_id = tbb::this_task_arena::current_thread_index();
                    reportProgress(workCompleted, tbb_thread_id);
                }
            }
        };

        tbb::blocked_range<int> range(0, nEvalPoints);
        tbb::parallel_for(range, run);
    };

    if (pde.absorptionCoeff > 0.0f) {
        splatBatch([&]() { return YukawaGreensFnFreeSpace<DIM>(pde.absorptionCoeff); });

    } else {
        splatBatch([]() { return HarmonicGreensFnFreeSpace<DIM>(); });
    }
}

template <typename T, size_t DIM>
void BoundaryValueCaching<T, DIM>::estimateSolutionNearBoundary(const PDE<T, DIM>& pde,
                                                                const WalkSettings& walkSettings,
                                                                bool useDistanceToAbsorbingBoundary,
                                                                float cutoffDistToBoundary, int nWalks,
                                                                EvaluationPoint<T, DIM>& evalPt) const
{
    float distToBoundary = useDistanceToAbsorbingBoundary ? evalPt.distToAbsorbingBoundary :
                                                            evalPt.distToReflectingBoundary;
    if (distToBoundary < cutoffDistToBoundary) {
        // NOTE: When the evaluation pt is on the boundary, this setup
        // evaluates the inward boundary normal aligned solution
        SamplePoint<T, DIM> samplePt(evalPt.pt, evalPt.normal, evalPt.type,
                                     EstimationQuantity::Solution, 1.0f,
                                     evalPt.distToAbsorbingBoundary,
                                     evalPt.distToReflectingBoundary);
        SampleStatistics<T, DIM> statistics;
        walkOnStars.solve(pde, walkSettings, nWalks, samplePt, statistics);

        // update statistics
        evalPt.reset();
        T solutionEstimate = statistics.getEstimatedSolution();
        if (evalPt.type == SampleType::OnAbsorbingBoundary) {
            evalPt.absorbingBoundaryStatistics.addSolutionEstimate(solutionEstimate);

        } else if (evalPt.type == SampleType::OnReflectingBoundary) {
            evalPt.reflectingBoundaryStatistics.addSolutionEstimate(solutionEstimate);

        } else {
            evalPt.sourceStatistics.addSolutionEstimate(solutionEstimate);
        }
    }
}

template <typename T, size_t DIM>
void BoundaryValueCaching<T, DIM>::estimateSolutionNearBoundary(const PDE<T, DIM>& pde,
                                                                const WalkSettings& walkSettings,
                                                                bool useDistanceToAbsorbingBoundary,
                                                                float cutoffDistToBoundary, int nWalks,
                                                                std::vector<EvaluationPoint<T, DIM>>& evalPts,
                                                                bool runSingleThreaded) const
{
    int nEvalPoints = (int)evalPts.size();
    if (runSingleThreaded) {
        for (int i = 0; i < nEvalPoints; i++) {
            estimateSolutionNearBoundary(pde, walkSettings, useDistanceToAbsorbingBoundary,
                                         cutoffDistToBoundary, nWalks, evalPts[i]);
        }

    } else {
        auto run = [&](const tbb::blocked_range<int>& range) {
            for (int i = range.begin(); i < range.end(); ++i) {
                estimateSolutionNearBoundary(pde, walkSettings, useDistanceToAbsorbingBoundary,
                                             cutoffDistToBoundary, nWalks, evalPts[i]);
            }
        };

        tbb::blocked_range<int> range(0, nEvalPoints);
        tbb::parallel_for(range, run);
    }
}

template <typename T, size_t DIM>
void BoundaryValueCaching<T, DIM>::setEstimationData(const PDE<T, DIM>& pde,
                                                     const WalkSettings& walkSettings,
                                                     int nWalksForSolutionEstimates,
                                                     int nWalksForGradientEstimates,
                                                     float robinCoeffCutoffForNormalDerivative,
                                                     bool useFiniteDifferences,
                                                     std::vector<int>& nWalks,
                                                     std::vector<SamplePoint<T, DIM>>& samplePts) const
{
    int nSamples = (int)samplePts.size();
    nWalks.resize(nSamples, 0);
    for (int i = 0; i < nSamples; i++) {
        SamplePoint<T, DIM>& samplePt = samplePts[i];

        if (samplePt.type == SampleType::OnAbsorbingBoundary) {
            if (useFiniteDifferences) {
                samplePt.type = SampleType::InDomain;
                samplePt.estimationQuantity = EstimationQuantity::Solution;

            } else {
                Vector<DIM> normal = samplePt.normal;
                if (walkSettings.solveDoubleSided && samplePt.estimateBoundaryNormalAligned) {
                    normal *= -1.0f;
                }

                samplePt.directionForDerivative = normal;
                samplePt.estimationQuantity = EstimationQuantity::SolutionAndGradient;
            }

            nWalks[i] = nWalksForGradientEstimates;

        } else if (samplePt.type == SampleType::OnReflectingBoundary) {
            if (!pde.areRobinConditionsPureNeumann) {
                bool returnBoundaryNormalAlignedValue = walkSettings.solveDoubleSided &&
                                                        samplePt.estimateBoundaryNormalAligned;
                samplePt.robinCoeff = pde.robinCoeff(samplePt.pt, samplePt.normal,
                                                     returnBoundaryNormalAlignedValue);
            }

            if (std::fabs(samplePt.robinCoeff) > robinCoeffCutoffForNormalDerivative) {
                Vector<DIM> normal = samplePt.normal;
                if (walkSettings.solveDoubleSided && samplePt.estimateBoundaryNormalAligned) {
                    normal *= -1.0f;
                }

                nWalks[i] = nWalksForGradientEstimates;
                samplePt.directionForDerivative = normal;
                samplePt.estimationQuantity = EstimationQuantity::SolutionAndGradient;

            } else {
                nWalks[i] = nWalksForSolutionEstimates;
                samplePt.estimationQuantity = EstimationQuantity::Solution;
            }

        } else {
            std::cerr << "BoundaryValueCaching::setEstimationData(): Invalid sample type!" << std::endl;
            exit(EXIT_FAILURE);
        }
    }
}

template <typename T, size_t DIM>
void BoundaryValueCaching<T, DIM>::setEstimatedBoundaryData(const PDE<T, DIM>& pde,
                                                            const WalkSettings& walkSettings,
                                                            float robinCoeffCutoffForNormalDerivative,
                                                            bool useFiniteDifferences,
                                                            std::vector<SamplePoint<T, DIM>>& samplePts,
                                                            std::vector<SampleStatistics<T, DIM>>& sampleStatistics) const
{
    for (int i = 0; i < (int)samplePts.size(); i++) {
        SamplePoint<T, DIM>& samplePt = samplePts[i];
        const SampleStatistics<T, DIM>& statistics = sampleStatistics[i];
        samplePt.solution = statistics.getEstimatedSolution();

        if (samplePt.type == SampleType::OnReflectingBoundary) {
            if (!walkSettings.ignoreReflectingBoundaryContribution) {
                bool returnBoundaryNormalAlignedValue = walkSettings.solveDoubleSided &&
                                                        samplePt.estimateBoundaryNormalAligned;
                if (pde.areRobinConditionsPureNeumann) {
                    samplePt.normalDerivative = pde.robin(samplePt.pt, samplePt.normal,
                                                          returnBoundaryNormalAlignedValue);

                } else {
                    samplePt.contribution = pde.robin(samplePt.pt, samplePt.normal,
                                                      returnBoundaryNormalAlignedValue);
                    if (std::fabs(samplePt.robinCoeff) > robinCoeffCutoffForNormalDerivative) {
                        samplePt.normalDerivative = statistics.getEstimatedDerivative();
                    }
                }
            }

        } else {
            if (useFiniteDifferences) {
                // use biased gradient estimates
                float signedDistance = queries.computeDistToAbsorbingBoundary(samplePt.pt, true);
                Vector<DIM> pt = samplePt.pt - signedDistance*samplePt.normal;

                bool returnBoundaryNormalAlignedValue = walkSettings.solveDoubleSided &&
                                                        signedDistance > 0.0f;
                T dirichlet = !walkSettings.ignoreAbsorbingBoundaryContribution ?
                              pde.dirichlet(pt, returnBoundaryNormalAlignedValue) : T(0.0f);

                samplePt.normalDerivative = dirichlet - samplePt.solution;
                samplePt.normalDerivative /= std::fabs(signedDistance);
                samplePt.type = SampleType::OnAbsorbingBoundary;

            } else {
                // use unbiased gradient estimates
                samplePt.normalDerivative = statistics.getEstimatedDerivative();
            }
        }
    }
}

template <typename T, size_t DIM>
template <typename GreensFn>
void BoundaryValueCaching<T, DIM>::splatBoundaryDataImpl(const SamplePoint<T, DIM>& samplePt,
                                                         const GreensFn& greensFn,
                                                         float radiusClamp,
                                                         float kernelRegularization,
                                                         float invKernelRegularization,
                                                         float robinCoeffCutoffForNormalDerivative,
                                                         EvaluationPoint<T, DIM>& evalPt) const
{
    // compute the contribution of the boundary sample
    const T& solution = samplePt.solution;
    const T& normalDerivative = samplePt.normalDerivative;
    const T& robin = samplePt.contribution;
    const Vector<DIM>& pt = samplePt.pt;
    Vector<DIM> n = samplePt.estimateBoundaryNormalAligned ? -samplePt.normal : samplePt.normal;
    float pdf = samplePt.pdf;
    float robinCoeff = samplePt.robinCoeff;

    float G, P;
    Vector<DIM> dG, dP;
    float r = 0.0f;
    if constexpr (std::is_same<GreensFn, HarmonicGreensFnFreeSpace<DIM>>::value) {
        if (kernelRegularization <= 0.0f) {
            float radiusClampPos = radiusClamp > 0.0f ? radiusClamp : 0.0f;
            float r2 = std::max(radiusClampPos*radiusClampPos, (pt - greensFn.x).squaredNorm());
            greensFn.evaluateAllFromDist2(r2, pt, n, G, P, dG, dP);
        } else {
            r = std::max(radiusClamp, (pt - greensFn.x).norm());
            greensFn.evaluateAll(r, pt, n, G, P, dG, dP);
        }
    } else {
        r = std::max(radiusClamp, (pt - greensFn.x).norm());
        greensFn.evaluateAll(r, pt, n, G, P, dG, dP);
    }

    if (!std::isfinite(G) || !std::isfinite(P) ||
        !std::isfinite(dG.squaredNorm()) || !std::isfinite(dP.squaredNorm())) {
        return;
    }

    if (kernelRegularization > 0.0f) {
        float rReg = r*invKernelRegularization;
        float regG, regP;
        KernelRegularization<DIM>::regularizationForGreensFnAndPoissonKernel(rReg, regG, regP);
        G *= regG;
        P *= regP;
    }

    T solutionEstimate;
    T gradientEstimate[DIM];
    bool onBoundary = evalPt.type == SampleType::OnAbsorbingBoundary ||
                      evalPt.type == SampleType::OnReflectingBoundary;
    float invPdf = 1.0f/pdf;
    float solScale = (onBoundary ? 2.0f : 1.0f)*invPdf;
    float gradScale = onBoundary ? 0.0f : invPdf; // FUTURE: estimate gradient on the boundary

    float absRobinCoeff = std::fabs(robinCoeff);
    if (absRobinCoeff > robinCoeffCutoffForNormalDerivative) {
        float invRobinCoeff = 1.0f/robinCoeff;
        float pInvR = P*invRobinCoeff;
        solutionEstimate = solScale*((G + pInvR)*normalDerivative - pInvR*robin);

        for (int i = 0; i < DIM; i++) {
            float dPInvR = dP[i]*invRobinCoeff;
            gradientEstimate[i] = gradScale*((dG[i] + dPInvR)*normalDerivative - dPInvR*robin);
        }

    } else if (absRobinCoeff > 0.0f) {
        solutionEstimate = solScale*(G*robin - (P + robinCoeff*G)*solution);

        for (int i = 0; i < DIM; i++) {
            gradientEstimate[i] = gradScale*(dG[i]*robin - (dP[i] + robinCoeff*dG[i])*solution);
        }

    } else {
        solutionEstimate = solScale*(G*normalDerivative - P*solution);

        for (int i = 0; i < DIM; i++) {
            gradientEstimate[i] = gradScale*(dG[i]*normalDerivative - dP[i]*solution);
        }
    }

    // update statistics
    if (samplePt.estimateBoundaryNormalAligned) {
        if (samplePt.type == SampleType::OnAbsorbingBoundary) {
            evalPt.absorbingBoundaryNormalAlignedStatistics.addSolutionAndGradientEstimate(solutionEstimate, gradientEstimate);

        } else if (samplePt.type == SampleType::OnReflectingBoundary) {
            evalPt.reflectingBoundaryNormalAlignedStatistics.addSolutionAndGradientEstimate(solutionEstimate, gradientEstimate);
        }

    } else {
        if (samplePt.type == SampleType::OnAbsorbingBoundary) {
            evalPt.absorbingBoundaryStatistics.addSolutionAndGradientEstimate(solutionEstimate, gradientEstimate);

        } else if (samplePt.type == SampleType::OnReflectingBoundary) {
            evalPt.reflectingBoundaryStatistics.addSolutionAndGradientEstimate(solutionEstimate, gradientEstimate);
        }
    }
}

template <typename T, size_t DIM>
template <typename GreensFn>
void BoundaryValueCaching<T, DIM>::splatSourceDataImpl(const SamplePoint<T, DIM>& samplePt,
                                                       const GreensFn& greensFn,
                                                       float radiusClamp,
                                                       float kernelRegularization,
                                                       float invKernelRegularization,
                                                       EvaluationPoint<T, DIM>& evalPt) const
{
    // compute the contribution of the source sample
    const T& source = samplePt.contribution;
    const Vector<DIM>& pt = samplePt.pt;
    float pdf = samplePt.pdf;

    float G;
    Vector<DIM> dG;
    float r = 0.0f;
    if constexpr (std::is_same<GreensFn, HarmonicGreensFnFreeSpace<DIM>>::value) {
        if (kernelRegularization <= 0.0f) {
            float radiusClampPos = radiusClamp > 0.0f ? radiusClamp : 0.0f;
            float r2 = std::max(radiusClampPos*radiusClampPos, (pt - greensFn.x).squaredNorm());
            greensFn.evaluateAndGradientFromDist2(r2, pt, G, dG);
        } else {
            r = std::max(radiusClamp, (pt - greensFn.x).norm());
            greensFn.evaluateAndGradient(r, pt, G, dG);
        }
    } else {
        r = std::max(radiusClamp, (pt - greensFn.x).norm());
        greensFn.evaluateAndGradient(r, pt, G, dG);
    }

    if (!std::isfinite(G) || !std::isfinite(dG.squaredNorm())) {
        return;
    }

    if (kernelRegularization > 0.0f) {
        float rReg = r*invKernelRegularization;
        G *= KernelRegularization<DIM>::regularizationForGreensFn(rReg);
    }

    bool onBoundary = evalPt.type == SampleType::OnAbsorbingBoundary ||
                      evalPt.type == SampleType::OnReflectingBoundary;
    float invPdf = 1.0f/pdf;
    float solScale = (onBoundary ? 2.0f : 1.0f)*invPdf;
    float gradScale = onBoundary ? 0.0f : invPdf; // FUTURE: estimate gradient on the boundary
    T solutionEstimate = (solScale*G)*source;

    T gradientEstimate[DIM];
    for (int i = 0; i < DIM; i++) {
        gradientEstimate[i] = (gradScale*dG[i])*source;
    }

    // update statistics
    evalPt.sourceStatistics.addSolutionAndGradientEstimate(solutionEstimate, gradientEstimate);
}

template <typename T, size_t DIM>
template <typename GreensFn>
void BoundaryValueCaching<T, DIM>::splatSampleImpl(const SamplePoint<T, DIM>& samplePt,
                                                   const GreensFn& greensFn,
                                                   float radiusClamp,
                                                   float kernelRegularization,
                                                   float invKernelRegularization,
                                                   float robinCoeffCutoffForNormalDerivative,
                                                   EvaluationPoint<T, DIM>& evalPt) const
{
    if (samplePt.type == SampleType::OnAbsorbingBoundary ||
        samplePt.type == SampleType::OnReflectingBoundary) {
        splatBoundaryDataImpl(samplePt, greensFn, radiusClamp, kernelRegularization,
                              invKernelRegularization, robinCoeffCutoffForNormalDerivative, evalPt);

    } else {
        splatSourceDataImpl(samplePt, greensFn, radiusClamp, kernelRegularization,
                            invKernelRegularization, evalPt);
    }
}

template <typename T, size_t DIM>
void BoundaryValueCaching<T, DIM>::splatBoundaryData(const SamplePoint<T, DIM>& samplePt,
                                                     const std::unique_ptr<GreensFnFreeSpace<DIM>>& greensFn,
                                                     float radiusClamp,
                                                     float kernelRegularization,
                                                     float robinCoeffCutoffForNormalDerivative,
                                                     EvaluationPoint<T, DIM>& evalPt) const
{
    float invKernelRegularization = kernelRegularization > 0.0f ? 1.0f/kernelRegularization : 0.0f;
    splatBoundaryDataImpl(samplePt, *greensFn, radiusClamp, kernelRegularization,
                          invKernelRegularization, robinCoeffCutoffForNormalDerivative, evalPt);
}

template <typename T, size_t DIM>
void BoundaryValueCaching<T, DIM>::splatSourceData(const SamplePoint<T, DIM>& samplePt,
                                                   const std::unique_ptr<GreensFnFreeSpace<DIM>>& greensFn,
                                                   float radiusClamp,
                                                   float kernelRegularization,
                                                   EvaluationPoint<T, DIM>& evalPt) const
{
    float invKernelRegularization = kernelRegularization > 0.0f ? 1.0f/kernelRegularization : 0.0f;
    splatSourceDataImpl(samplePt, *greensFn, radiusClamp, kernelRegularization,
                        invKernelRegularization, evalPt);
}

template <typename T, size_t DIM>
BoundaryValueCachingSolver<T, DIM>::BoundaryValueCachingSolver(const GeometricQueries<DIM>& queries_,
                                                               std::shared_ptr<BoundarySampler<T, DIM>> absorbingBoundarySampler_,
                                                               std::shared_ptr<BoundarySampler<T, DIM>> reflectingBoundarySampler_,
                                                               std::shared_ptr<DomainSampler<T, DIM>> domainSampler_):
                                                               queries(queries_),
                                                               absorbingBoundarySampler(absorbingBoundarySampler_),
                                                               reflectingBoundarySampler(reflectingBoundarySampler_),
                                                               domainSampler(domainSampler_), walkOnStars(queries),
                                                               boundaryValueCaching(queries, walkOnStars)
{
    // do nothing
}

template <typename T, size_t DIM>
void BoundaryValueCachingSolver<T, DIM>::generateSamples(int absorbingBoundaryCacheSize,
                                                         int reflectingBoundaryCacheSize,
                                                         int domainCacheSize,
                                                         float normalOffsetForAbsorbingBoundary,
                                                         float normalOffsetForReflectingBoundary,
                                                         bool solveDoubleSided)
{
    absorbingBoundarySampler->generateSamples(absorbingBoundarySampler->getSampleCount(absorbingBoundaryCacheSize, false),
                                              SampleType::OnAbsorbingBoundary, normalOffsetForAbsorbingBoundary,
                                              queries, absorbingBoundaryCache, false);
    if (solveDoubleSided) {
        absorbingBoundarySampler->generateSamples(absorbingBoundarySampler->getSampleCount(absorbingBoundaryCacheSize, true),
                                                  SampleType::OnAbsorbingBoundary, normalOffsetForAbsorbingBoundary,
                                                  queries, absorbingBoundaryCacheNormalAligned, true);
    }

    reflectingBoundarySampler->generateSamples(reflectingBoundarySampler->getSampleCount(reflectingBoundaryCacheSize, false),
                                               SampleType::OnReflectingBoundary, normalOffsetForReflectingBoundary,
                                               queries, reflectingBoundaryCache, false);
    if (solveDoubleSided) {
        reflectingBoundarySampler->generateSamples(reflectingBoundarySampler->getSampleCount(reflectingBoundaryCacheSize, true),
                                                   SampleType::OnReflectingBoundary, normalOffsetForReflectingBoundary,
                                                   queries, reflectingBoundaryCacheNormalAligned, true);
    }

    domainSampler->generateSamples(domainCacheSize, queries, domainCache);
}

template <typename T, size_t DIM>
void BoundaryValueCachingSolver<T, DIM>::computeSampleEstimates(const PDE<T, DIM>& pde,
                                                                const WalkSettings& walkSettings,
                                                                int nWalksForSolutionEstimates,
                                                                int nWalksForGradientEstimates,
                                                                float robinCoeffCutoffForNormalDerivative,
                                                                bool useFiniteDifferences,
                                                                bool runSingleThreaded,
                                                                std::function<void(int,int)> reportProgress)
{
    boundaryValueCaching.computeBoundaryEstimates(pde, walkSettings, nWalksForSolutionEstimates,
                                                  nWalksForGradientEstimates, robinCoeffCutoffForNormalDerivative,
                                                  absorbingBoundaryCache, useFiniteDifferences,
                                                  runSingleThreaded, reportProgress);
    boundaryValueCaching.computeBoundaryEstimates(pde, walkSettings, nWalksForSolutionEstimates,
                                                  nWalksForGradientEstimates, robinCoeffCutoffForNormalDerivative,
                                                  absorbingBoundaryCacheNormalAligned, useFiniteDifferences,
                                                  runSingleThreaded, reportProgress);
    boundaryValueCaching.computeBoundaryEstimates(pde, walkSettings, nWalksForSolutionEstimates,
                                                  nWalksForGradientEstimates, robinCoeffCutoffForNormalDerivative,
                                                  reflectingBoundaryCache, useFiniteDifferences,
                                                  runSingleThreaded, reportProgress);
    boundaryValueCaching.computeBoundaryEstimates(pde, walkSettings, nWalksForSolutionEstimates,
                                                  nWalksForGradientEstimates, robinCoeffCutoffForNormalDerivative,
                                                  reflectingBoundaryCacheNormalAligned, useFiniteDifferences,
                                                  runSingleThreaded, reportProgress);
    boundaryValueCaching.setSourceValues(pde, domainCache, runSingleThreaded);
}

template <typename T, size_t DIM>
void BoundaryValueCachingSolver<T, DIM>::splat(const PDE<T, DIM>& pde,
                                               float radiusClamp,
                                               float kernelRegularization,
                                               float robinCoeffCutoffForNormalDerivative,
                                               float cutoffDistToAbsorbingBoundary,
                                               float cutoffDistToReflectingBoundary,
                                               std::vector<EvaluationPoint<T, DIM>>& evalPts,
                                               std::function<void(int, int)> reportProgress) const
{
    boundaryValueCaching.splat(pde, absorbingBoundaryCache, radiusClamp, kernelRegularization,
                               robinCoeffCutoffForNormalDerivative, cutoffDistToAbsorbingBoundary,
                               cutoffDistToReflectingBoundary, evalPts, reportProgress);
    boundaryValueCaching.splat(pde, absorbingBoundaryCacheNormalAligned, radiusClamp, kernelRegularization,
                               robinCoeffCutoffForNormalDerivative, cutoffDistToAbsorbingBoundary,
                               cutoffDistToReflectingBoundary, evalPts, reportProgress);
    boundaryValueCaching.splat(pde, reflectingBoundaryCache, radiusClamp, kernelRegularization,
                               robinCoeffCutoffForNormalDerivative, cutoffDistToAbsorbingBoundary,
                               cutoffDistToReflectingBoundary, evalPts, reportProgress);
    boundaryValueCaching.splat(pde, reflectingBoundaryCacheNormalAligned, radiusClamp, kernelRegularization,
                               robinCoeffCutoffForNormalDerivative, cutoffDistToAbsorbingBoundary,
                               cutoffDistToReflectingBoundary, evalPts, reportProgress);
    boundaryValueCaching.splat(pde, domainCache, radiusClamp, kernelRegularization,
                               robinCoeffCutoffForNormalDerivative, cutoffDistToAbsorbingBoundary,
                               cutoffDistToReflectingBoundary, evalPts, reportProgress);
}

template <typename T, size_t DIM>
void BoundaryValueCachingSolver<T, DIM>::estimateSolutionNearBoundary(const PDE<T, DIM>& pde,
                                                                      const WalkSettings& walkSettings,
                                                                      float cutoffDistToAbsorbingBoundary,
                                                                      float cutoffDistToReflectingBoundary,
                                                                      int nWalksForSolutionEstimates,
                                                                      std::vector<EvaluationPoint<T, DIM>>& evalPts,
                                                                      bool runSingleThreaded) const
{
    boundaryValueCaching.estimateSolutionNearBoundary(pde, walkSettings, true, cutoffDistToAbsorbingBoundary,
                                                      nWalksForSolutionEstimates, evalPts, runSingleThreaded);
    boundaryValueCaching.estimateSolutionNearBoundary(pde, walkSettings, false, cutoffDistToReflectingBoundary,
                                                      nWalksForSolutionEstimates, evalPts, runSingleThreaded);
}

template <typename T, size_t DIM>
const std::vector<SamplePoint<T, DIM>>& BoundaryValueCachingSolver<T, DIM>::getAbsorbingBoundaryCache(bool returnBoundaryNormalAligned) const
{
    return returnBoundaryNormalAligned ? absorbingBoundaryCacheNormalAligned : absorbingBoundaryCache;
}

template <typename T, size_t DIM>
const std::vector<SamplePoint<T, DIM>>& BoundaryValueCachingSolver<T, DIM>::getReflectingBoundaryCache(bool returnBoundaryNormalAligned) const
{
    return returnBoundaryNormalAligned ? reflectingBoundaryCacheNormalAligned : reflectingBoundaryCache;
}

template <typename T, size_t DIM>
const std::vector<SamplePoint<T, DIM>>& BoundaryValueCachingSolver<T, DIM>::getDomainCache() const
{
    return domainCache;
}

} // bvc

} // zombie
