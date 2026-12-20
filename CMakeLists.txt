cmake_minimum_required(VERSION 3.16)
project(optimsolution LANGUAGES C CXX)

# ---------------------------------------------------------------------
# Global C++ settings
# ---------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# All source files are UTF-8 (comments contain Greek / math symbols, the GUI
# has Unicode string literals). Without /utf-8 MSVC reads them in the system
# code page (e.g. 1253 Greek): warning C4819 and garbled non-ASCII literals.
if(MSVC)
    add_compile_options(/utf-8)
endif()

# Do NOT set CMAKE_BUILD_TYPE here (VS is multi-config).
# Use: cmake --build build --config Debug/Release

# ---------------------------------------------------------------------
# Core library
# ---------------------------------------------------------------------
add_library(optimcore
    src/problems/bbob.cpp
    src/problems/coco/bbob_coco.c
    src/problems/rastrigin.cpp
    src/problems/rosenbrock.cpp
    src/problems/potential.cpp
    src/problems/ackley.cpp
    src/problems/sphere.cpp
    src/problems/griewank.cpp
    src/problems/levy.cpp
    src/problems/attractivesector.cpp
    src/problems/bohachevsky1.cpp
    src/problems/bohachevsky2.cpp
    src/problems/bohachevsky3.cpp
    src/problems/branin.cpp
    src/problems/camel.cpp
    src/problems/cigar.cpp
    src/problems/cosinemixture.cpp
    src/problems/differentpowers.cpp
    src/problems/diracproblem.cpp
    src/problems/easom.cpp
    src/problems/ellipsoidal.cpp
    src/problems/equalmaxima.cpp
    src/problems/expotential.cpp
    src/problems/goldstein.cpp
    src/problems/griewankrosenbrock.cpp
    src/problems/hansen.cpp
    src/problems/hartmann3.cpp
    src/problems/hartmann6.cpp
    src/problems/rastrigin2.cpp
    src/problems/rotatedrosenbrock.cpp
    src/problems/shekel5.cpp
    src/problems/shekel7.cpp
    src/problems/shekel10.cpp
    src/problems/shubert.cpp
    src/problems/stepellipsoidal.cpp
    src/problems/test2n.cpp
    src/problems/test30n.cpp
    src/problems/antennaarray.cpp
    src/problems/antennaula.cpp
    src/problems/bifunctionalcatalyst.cpp
    src/problems/bucherastrigin.cpp
    src/problems/cassini.cpp
    src/problems/ded1.cpp
    src/problems/ded2.cpp
    src/problems/eld1.cpp
    src/problems/eld2.cpp
    src/problems/eld3.cpp
    src/problems/eld4.cpp
    src/problems/eld5.cpp
    src/problems/fmsynth.cpp
    src/problems/gallagher101.cpp
    src/problems/gallagher21.cpp
    src/problems/heatexchanger.cpp
    src/problems/himmelblau.cpp
    src/problems/hydrothermal.cpp
    src/problems/ik6dof.cpp
    src/problems/katsuura.cpp
    src/problems/lunacekbirastrigin.cpp
    src/problems/messenger.cpp
    src/problems/michalewicz.cpp
    src/problems/ofdmpower.cpp
    src/problems/polyphase.cpp
    src/problems/portfoliomv.cpp
    src/problems/schaffer.cpp
    src/problems/schwefel.cpp
    src/problems/tandem.cpp
    src/problems/tersoffb.cpp
    src/problems/tersoffc.cpp
    src/problems/tnep.cpp
    src/problems/transmissionpricing.cpp
    src/problems/vibratingplatform.cpp
    src/problems/weierstrass.cpp
    src/problems/wirelesscoverage.cpp
    src/problems/zakharov.cpp
    src/problems/booth.cpp
    src/problems/beale.cpp
    src/problems/matyas.cpp
    src/problems/mccormick.cpp
    src/problems/colville.cpp
    src/problems/dixonprice.cpp
    src/problems/trid.cpp
    src/problems/powell.cpp
    src/problems/alpine1.cpp
    src/problems/salomon.cpp
    src/problems/whitley.cpp
    src/problems/perm.cpp
    src/problems/cassini1.cpp
    src/problems/sagas.cpp
    src/problems/gtoc1.cpp
    src/problems/rosetta.cpp
    src/problems/stirredtankreactor.cpp
    src/problems/weldedbeam.cpp
    src/problems/speedreducer.cpp
    src/problems/pressurevessel.cpp
    src/problems/springdesign.cpp
    src/problems/cantileverbeam.cpp
    src/problems/threebartruss.cpp
    src/problems/geartrain.cpp
    src/problems/eggholder.cpp
    src/problems/crossintray.cpp
    src/problems/holdertable.cpp
    src/problems/bukinn6.cpp
    src/problems/dropwave.cpp
    src/problems/langermann.cpp
    src/problems/vincent.cpp
    src/problems/fiveunevenpeaktrap.cpp
    src/problems/sinusoidal.cpp
    src/problems/gascycle.cpp
    src/problems/gkls.cpp
    src/problems/gkls250.cpp
    src/problems/gkls350.cpp
    src/problems/gkls2100.cpp
    src/problems/cec2022_zakharov.cpp	
    src/problems/cec2022_rosenbrock.cpp	
    src/problems/cec2022_schafferf7.cpp	
    src/problems/cec2022_noncontinuous_rastrigin.cpp
    src/problems/cec2022_levy.cpp
    src/problems/cec2022_hybrid2.cpp
    src/problems/cec2022_hybrid10.cpp
    src/problems/cec2022_hybrid6.cpp
    src/problems/cec2022_composition1.cpp	
    src/problems/cec2022_composition2.cpp	
    src/problems/cec2022_composition6.cpp
    src/problems/cec2022_composition7.cpp
    src/problems/cec2017_f1.cpp
    src/problems/cec2017_f3.cpp
    src/problems/cec2017_f4.cpp
    src/problems/cec2017_f5.cpp
    src/problems/cec2017_f6.cpp
    src/problems/cec2017_f7.cpp
    src/problems/cec2017_f8.cpp
    src/problems/cec2017_f9.cpp
    src/problems/cec2017_f10.cpp
    src/problems/cec2017_f11.cpp
    src/problems/cec2017_f12.cpp
    src/problems/cec2017_f13.cpp
    src/problems/cec2017_f14.cpp
    src/problems/cec2017_f15.cpp
    src/problems/cec2017_f16.cpp
    src/problems/cec2017_f17.cpp
    src/problems/cec2017_f18.cpp
    src/problems/cec2017_f19.cpp
    src/problems/cec2017_f20.cpp
    src/problems/cec2017_f21.cpp
    src/problems/cec2017_f22.cpp
    src/problems/cec2017_f23.cpp
    src/problems/cec2017_f24.cpp
    src/problems/cec2017_f25.cpp
    src/problems/cec2017_f26.cpp
    src/problems/cec2017_f27.cpp
    src/problems/cec2017_f28.cpp
    src/problems/cec2017_f29.cpp
    src/problems/cec2017_f30.cpp
    src/problems/cec2013lsgo_f1.cpp
    src/problems/cec2013lsgo_f2.cpp
    src/problems/cec2013lsgo_f3.cpp
    src/problems/cec2013lsgo_f4.cpp
    src/problems/cec2013lsgo_f5.cpp
    src/problems/cec2013lsgo_f6.cpp
    src/problems/cec2013lsgo_f7.cpp
    src/problems/cec2013lsgo_f8.cpp
    src/problems/cec2013lsgo_f9.cpp
    src/problems/cec2013lsgo_f10.cpp
    src/problems/cec2013lsgo_f11.cpp
    src/problems/cec2013lsgo_f12.cpp
    src/problems/cec2013lsgo_f13.cpp
    src/problems/cec2013lsgo_f14.cpp
    src/problems/cec2013lsgo_f15.cpp
    src/problems/zdt1.cpp
    src/problems/zdt2.cpp
    src/problems/zdt3.cpp
    src/problems/zdt4.cpp
	
	src/problems/weatherirrigation.cpp	
	src/problems/smartportenergy.cpp		
	src/problems/datacentercooling.cpp	
	src/problems/interceptorguidance.cpp	
	src/methods/arq.cpp
    src/methods/de.cpp
    src/methods/pso.cpp
    src/methods/mscso.cpp
    src/methods/emscso.cpp
    src/methods/turbo.cpp
    src/methods/rembo.cpp
    src/methods/ccdg2.cpp
    src/methods/shadeils.cpp
    src/methods/grace.cpp
    src/methods/qhop.cpp
    src/methods/mts.cpp
    src/methods/mos.cpp
    src/methods/mlshadespa.cpp
    src/methods/ccrdg3.cpp
    src/methods/snake.cpp
    src/methods/flood.cpp
    src/methods/cpo.cpp
    src/methods/wso.cpp
    src/methods/cso.cpp
    src/methods/lmmaes.cpp
    src/methods/vkdcmaes.cpp
    src/methods/rmes.cpp
    src/methods/mmes.cpp
    src/methods/ga.cpp
	src/methods/aco.cpp
    src/methods/acor.cpp
    src/methods/sa.cpp
    src/methods/woa.cpp
    src/methods/mewoa.cpp
    src/methods/rdex.cpp
    src/methods/rde.cpp
    src/methods/peao.cpp
    src/methods/abc.cpp
    src/methods/gwo.cpp
    src/methods/egco.cpp
    src/methods/gao.cpp
    src/methods/ppso.cpp
    src/methods/pde.cpp
    src/methods/pga.cpp
    src/methods/psioa.cpp
    src/methods/sioa.cpp
    src/methods/sao.cpp
    src/methods/psao.cpp
    src/methods/bho.cpp
    src/methods/tridentde.cpp
    src/methods/mlshaderl.cpp
    src/methods/jso.cpp
    src/methods/mjso.cpp
    src/methods/ea4eig.cpp
    src/methods/ude3.cpp
    src/methods/jde.cpp
    src/methods/sade.cpp
    src/methods/cmaes.cpp 
    src/methods/clpso.cpp
    src/methods/tlbo.cpp
    src/methods/jaya.cpp	
    src/methods/sca.cpp	
    src/methods/fa.cpp		
    src/methods/ba.cpp
    src/methods/hs.cpp
    src/methods/cs.cpp
    src/methods/so.cpp	
    src/methods/gsa.cpp	
    src/methods/alo.cpp
    src/methods/hho.cpp
    src/methods/mfo.cpp
    src/methods/bbo.cpp
    src/methods/clonalg.cpp
    src/methods/ssa.cpp
    src/methods/ao.cpp
    src/methods/hgs.cpp
    src/methods/runopt.cpp
    src/methods/info.cpp
    src/methods/rime.cpp
    src/methods/gjo.cpp
    src/methods/bwo.cpp
    src/methods/ngo.cpp
    src/methods/dbo.cpp
    src/methods/golf.cpp
    src/methods/avoa.cpp
    src/methods/rsa.cpp
    src/methods/da.cpp
    src/methods/coa.cpp
    src/methods/shade.cpp
    src/methods/rcmaes.cpp
    src/methods/direct.cpp
    src/methods/chs.cpp
    src/methods/fbtde.cpp
    src/methods/mvo.cpp
    src/methods/sma.cpp
    src/methods/mpa.cpp
    src/methods/eo.cpp
    src/methods/wca.cpp
    src/methods/kh.cpp
    src/methods/hba.cpp
	src/methods/arq2.cpp
	src/methods/ude.cpp
	src/methods/atde.cpp
	src/methods/gahs.cpp	
	src/methods/nlshadelbc.cpp
	src/methods/lracmaes.cpp
	src/methods/lmcmaes.cpp
	src/methods/sparq.cpp	
	src/methods/lsrtde.cpp
	src/methods/imspsodni.cpp
	src/methods/spso2011.cpp
	src/methods/hclpso.cpp
	src/methods/olpso.cpp
	src/methods/glpso.cpp
	src/methods/apso.cpp
	src/methods/dmspso.cpp
	

    src/methods/nsga2.cpp
    src/methods/moead.cpp
    src/methods/mopso.cpp

    src/problems/nn_problem.cpp
    src/localsearch.cpp
    src/third_party/bobyqa/bobyqa.c
    src/local_methods.cpp
    src/factory.cpp
    src/options.cpp
    src/stop.cpp
    src/config.cpp
    src/sensitivity.cpp
    src/init.cpp
    src/profiler.cpp
    src/uscore.cpp
)

target_include_directories(optimcore PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---------------------------------------------------------------------
# Ablation variants of the integrity audit (src/methods/ablation/):
# <m>_ti = the method with its origin-dependent operator rewritten on
# differences of positions.
# Used only by the audit's "Ablation variants" option (research for the
# audit article). The original methods in src/methods/ are untouched.
# Configure with -DOPTIMSOLUTION_ABLATION_VARIANTS=OFF, or delete the
# folder src/methods/ablation/, to build without them.
# ---------------------------------------------------------------------
option(OPTIMSOLUTION_ABLATION_VARIANTS "Build the ablation variants of the integrity audit" ON)
if(OPTIMSOLUTION_ABLATION_VARIANTS AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/methods/ablation)
    file(GLOB OPTIMSOLUTION_ABLATION_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/methods/ablation/*.cpp)
    target_sources(optimcore PRIVATE ${OPTIMSOLUTION_ABLATION_SOURCES})
    target_compile_definitions(optimcore PRIVATE OPTIMSOLUTION_ABLATION=1)
endif()

# ---------------------------------------------------------------------
# OpenMP (optional, used for parallel independent runs)
# ---------------------------------------------------------------------
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
    target_link_libraries(optimcore PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(optimcore PUBLIC OPTIM_HAVE_OPENMP=1)
    message(STATUS "optimsolution: OpenMP found -> parallel runs available (config: [global] parallel_runs / omp_threads)")
else()
    message(STATUS "optimsolution: OpenMP not found -> parallel runs disabled (serial fallback)")
endif()

# ---------------------------------------------------------------------
# CLI executable (console subsystem)
# ---------------------------------------------------------------------
add_executable(optimsolution src/main.cpp src/mode_nnlandscape.cpp src/mode_portfolio.cpp src/mode_complexity.cpp src/mode_audit.cpp src/mode_novelty.cpp)
target_link_libraries(optimsolution PRIVATE optimcore)

# Optional self-tests. Off by default.
#   audit_selftest          integrity audit on synthetic methods with known defects (src/test_audit.cpp)
#   novelty_stats_selftest  statistics of --novelty vs scipy / brute force / simulation (src/test_novelty_stats.cpp)
#   novelty_selftest        --novelty end to end on synthetic methods with known relations (src/test_novelty.cpp)
#   novelty_bound_sim       simulation of the equivalence bounds of --novelty (src/test_novelty_bounds.cpp)
option(OPTIMSOLUTION_BUILD_TESTS "Build the self-tests (audit_selftest, novelty_stats_selftest, novelty_selftest, novelty_bound_sim)" OFF)
if(OPTIMSOLUTION_BUILD_TESTS)
    add_executable(audit_selftest src/test_audit.cpp src/mode_audit.cpp)
    target_link_libraries(audit_selftest PRIVATE optimcore)
    add_executable(novelty_stats_selftest src/test_novelty_stats.cpp)
    target_include_directories(novelty_stats_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_executable(novelty_selftest src/test_novelty.cpp src/mode_novelty.cpp)
    target_link_libraries(novelty_selftest PRIVATE optimcore)
    add_executable(novelty_bound_sim src/test_novelty_bounds.cpp)
    target_include_directories(novelty_bound_sim PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
endif()

# ---------------------------------------------------------------------
# GUI (defined by -DCMAKE_PROJECT_INCLUDE=cmake/optimsolution_gui.cmake)
# ---------------------------------------------------------------------
if(COMMAND optimsolution_add_gui)
    optimsolution_add_gui()
endif()
