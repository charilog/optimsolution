#include "factory.h"
#include "utils.h"

// problems
#include "problems/ackley.h"
#include "problems/attractivesector.h"
#include "problems/bohachevsky1.h"
#include "problems/bohachevsky2.h"
#include "problems/bohachevsky3.h"
#include "problems/branin.h"
#include "problems/camel.h"
#include "problems/cigar.h"
#include "problems/cosinemixture.h"
#include "problems/cassini.h"
#include "problems/ded1.h"
#include "problems/ded2.h"
#include "problems/differentpowers.h"
#include "problems/diracproblem.h"
#include "problems/eld1.h"
#include "problems/eld2.h"
#include "problems/eld3.h"
#include "problems/eld4.h"
#include "problems/eld5.h"
#include "problems/easom.h"
#include "problems/ellipsoidal.h"
#include "problems/equalmaxima.h"
#include "problems/expotential.h"
#include "problems/goldstein.h"
#include "problems/griewank.h"
#include "problems/griewankrosenbrock.h"
#include "problems/hansen.h"
#include "problems/hartmann3.h"
#include "problems/hartmann6.h"
#include "problems/rotatedrosenbrock.h"
#include "problems/shekel5.h"
#include "problems/shekel7.h"
#include "problems/shekel10.h"
#include "problems/shubert.h"
#include "problems/stepellipsoidal.h"
#include "problems/test2n.h"
#include "problems/test30n.h"
#include "problems/antennaarray.h"
#include "problems/antennaula.h"
#include "problems/bifunctionalcatalyst.h"
#include "problems/bucherastrigin.h"
#include "problems/fmsynth.h"
#include "problems/gallagher101.h"
#include "problems/gallagher21.h"
#include "problems/bbob.h"
#include "problems/heatexchanger.h"
#include "problems/himmelblau.h"
#include "problems/hydrothermal.h"
#include "problems/ik6dof.h"
#include "problems/katsuura.h"
#include "problems/levy.h"
#include "problems/lunacekbirastrigin.h"
#include "problems/messenger.h"
#include "problems/michalewicz.h"
#include "problems/ofdmpower.h"
#include "problems/polyphase.h"
#include "problems/portfoliomv.h"
#include "problems/potential.h"
#include "problems/rastrigin.h"
#include "problems/rastrigin2.h"
#include "problems/rosenbrock.h"
#include "problems/schaffer.h"
#include "problems/schwefel.h"
#include "problems/sphere.h"
#include "problems/tandem.h"
#include "problems/tersoffb.h"
#include "problems/tersoffc.h"
#include "problems/tnep.h"
#include "problems/transmissionpricing.h"
#include "problems/vibratingplatform.h"
#include "problems/weierstrass.h"
#include "problems/wirelesscoverage.h"
#include "problems/zakharov.h"
#include "problems/booth.h"
#include "problems/beale.h"
#include "problems/matyas.h"
#include "problems/mccormick.h"
#include "problems/colville.h"
#include "problems/dixonprice.h"
#include "problems/trid.h"
#include "problems/powell.h"
#include "problems/alpine1.h"
#include "problems/salomon.h"
#include "problems/whitley.h"
#include "problems/perm.h"
#include "problems/cassini1.h"
#include "problems/sagas.h"
#include "problems/gtoc1.h"
#include "problems/rosetta.h"
#include "problems/stirredtankreactor.h"
#include "problems/weldedbeam.h"
#include "problems/speedreducer.h"
#include "problems/pressurevessel.h"
#include "problems/springdesign.h"
#include "problems/cantileverbeam.h"
#include "problems/threebartruss.h"
#include "problems/geartrain.h"
#include "problems/eggholder.h"
#include "problems/crossintray.h"
#include "problems/holdertable.h"
#include "problems/bukinn6.h"
#include "problems/dropwave.h"
#include "problems/langermann.h"
#include "problems/vincent.h"
#include "problems/fiveunevenpeaktrap.h"
#include "problems/gascycle.h"
#include "problems/sinusoidal.h"
#include "problems/gkls250.h"
#include "problems/gkls350.h"
#include "problems/gkls2100.h"
#include "problems/cec2022_zakharov.h"
#include "problems/cec2022_rosenbrock.h"
#include "problems/cec2022_schafferf7.h"
#include "problems/cec2022_noncontinuous_rastrigin.h"
#include "problems/cec2022_levy.h"
#include "problems/cec2022_hybrid2.h"
#include "problems/cec2022_hybrid10.h"
#include "problems/cec2022_hybrid6.h"
#include "problems/cec2022_composition1.h"
#include "problems/cec2022_composition2.h"
#include "problems/cec2022_composition6.h"
#include "problems/cec2022_composition7.h"
#include "problems/cec2017_f1.h"
#include "problems/cec2017_f3.h"
#include "problems/cec2017_f4.h"
#include "problems/cec2017_f5.h"
#include "problems/cec2017_f6.h"
#include "problems/cec2017_f7.h"
#include "problems/cec2017_f8.h"
#include "problems/cec2017_f9.h"
#include "problems/cec2017_f10.h"
#include "problems/cec2017_f11.h"
#include "problems/cec2017_f12.h"
#include "problems/cec2017_f13.h"
#include "problems/cec2017_f14.h"
#include "problems/cec2017_f15.h"
#include "problems/cec2017_f16.h"
#include "problems/cec2017_f17.h"
#include "problems/cec2017_f18.h"
#include "problems/cec2017_f19.h"
#include "problems/cec2017_f20.h"
#include "problems/cec2017_f21.h"
#include "problems/cec2017_f22.h"
#include "problems/cec2017_f23.h"
#include "problems/cec2017_f24.h"
#include "problems/cec2017_f25.h"
#include "problems/cec2017_f26.h"
#include "problems/cec2017_f27.h"
#include "problems/cec2017_f28.h"
#include "problems/cec2017_f29.h"
#include "problems/cec2017_f30.h"
#include "problems/cec2013lsgo_f1.h"
#include "problems/cec2013lsgo_f2.h"
#include "problems/cec2013lsgo_f3.h"
#include "problems/cec2013lsgo_f4.h"
#include "problems/cec2013lsgo_f5.h"
#include "problems/cec2013lsgo_f6.h"
#include "problems/cec2013lsgo_f7.h"
#include "problems/cec2013lsgo_f8.h"
#include "problems/cec2013lsgo_f9.h"
#include "problems/cec2013lsgo_f10.h"
#include "problems/cec2013lsgo_f11.h"
#include "problems/cec2013lsgo_f12.h"
#include "problems/cec2013lsgo_f13.h"
#include "problems/cec2013lsgo_f14.h"
#include "problems/cec2013lsgo_f15.h"
#include "problems/zdt1.h"
#include "problems/zdt2.h"
#include "problems/zdt3.h"
#include "problems/zdt4.h"

#include "problems/weatherirrigation.h"
#include "problems/interceptorguidance.h"
#include "problems/smartportenergy.h"
#include "problems/datacentercooling.h"// methods
#include "methods/arq.h"
#include "methods/de.h"
#include "methods/pso.h"
#include "methods/mscso.h"
#include "methods/emscso.h"
#include "methods/turbo.h"
#include "methods/rembo.h"
#include "methods/ccdg2.h"
#include "methods/shadeils.h"
#include "methods/grace.h"
#include "methods/qhop.h"
#include "methods/mts.h"
#include "methods/mos.h"
#include "methods/mlshadespa.h"
#include "methods/ccrdg3.h"
#include "methods/snake.h"
#include "methods/flood.h"
#include "methods/cpo.h"
#include "methods/wso.h"
#include "methods/cso.h"
#include "methods/lmmaes.h"
#include "methods/vkdcmaes.h"
#include "methods/rmes.h"
#include "methods/mmes.h"
#include "methods/ga.h" 
#include "methods/aco.h"
#include "methods/acor.h"
#include "methods/sa.h"
#include "methods/woa.h"
#ifdef OPTIMSOLUTION_ABLATION
#include "methods/ablation/woa_ti.h"
#include "methods/ablation/gwo_ti.h"
#include "methods/ablation/sca_ti.h"
#include "methods/ablation/hho_ti.h"
#include "methods/ablation/hba_ti.h"
#include "methods/ablation/eo_ti.h"
#include "methods/ablation/mpa_ti.h"
#include "methods/ablation/jaya_ti.h"
#include "methods/ablation/tlbo_ti.h"
#include "methods/ablation/mscso_ti.h"
#include "methods/ablation/emscso_ti.h"
#include "methods/ablation/mewoa_ti.h"
#include "methods/ablation/peao_ti.h"
#endif
#include "methods/mewoa.h"
#include "methods/rdex.h"
#include "methods/rde.h"
#include "methods/peao.h"
#include "methods/abc.h" 
#include "methods/gwo.h" 
#include "methods/egco.h"
#include "methods/gao.h"
#include "methods/ppso.h"
#include "methods/pde.h"
#include "methods/pga.h"
#include "methods/psioa.h"
#include "methods/sioa.h"
#include "methods/sao.h"
#include "methods/psao.h"
#include "methods/bho.h"
#include "methods/tridentde.h"
#include "methods/mlshaderl.h"
#include "methods/jso.h"
#include "methods/mjso.h"
#include "methods/ea4eig.h"
#include "methods/ude3.h"
#include "methods/jde.h"
#include "methods/sade.h"
#include "methods/cmaes.h"
#include "methods/clpso.h"
#include "methods/tlbo.h"
#include "methods/jaya.h"
#include "methods/sca.h"
#include "methods/fa.h"
#include "methods/ba.h"
#include "methods/hs.h"
#include "methods/cs.h"
#include "methods/so.h"
#include "methods/gsa.h"
#include "methods/alo.h"
#include "methods/hho.h"
#include "methods/mfo.h"
#include "methods/bbo.h"
#include "methods/clonalg.h"
#include "methods/ssa.h"
#include "methods/ao.h"
#include "methods/hgs.h"
#include "methods/runopt.h"
#include "methods/info.h"
#include "methods/rime.h"
#include "methods/gjo.h"
#include "methods/bwo.h"
#include "methods/ngo.h"
#include "methods/dbo.h"
#include "methods/golf.h"
#include "methods/avoa.h"
#include "methods/rsa.h"
#include "methods/da.h"
#include "methods/coa.h"
#include "methods/shade.h"
#include "methods/rcmaes.h"
#include "methods/direct.h"
#include "methods/chs.h"
#include "methods/fbtde.h"
#include "methods/mvo.h"
#include "methods/sma.h"
#include "methods/mpa.h"
#include "methods/eo.h"
#include "methods/wca.h"
#include "methods/kh.h"
#include "methods/hba.h"
#include "methods/arq2.h"
#include "methods/ude.h"
#include "methods/atde.h"
#include "methods/gahs.h"
#include "methods/nlshadelbc.h"
#include "methods/lracmaes.h"
#include "methods/lmcmaes.h"
#include "methods/sparq.h"
#include "methods/lsrtde.h"
#include "methods/imspsodni.h"
#include "methods/spso2011.h"
#include "methods/hclpso.h"
#include "methods/olpso.h"
#include "methods/glpso.h"
#include "methods/apso.h"
#include "methods/dmspso.h"


// local methods
#include "local_methods.h"

// multi-objective methods (optional; additive)
#include "methods/nsga2.h"
#include "methods/moead.h"
#include "methods/mopso.h"

namespace optimsolution {

std::unique_ptr<Problem> makeProblem(const std::string& raw) {
    auto name = toLower(raw);
    if (name == "rastrigin")  return std::make_unique<Rastrigin>();
    if (name == "rosenbrock") return std::make_unique<Rosenbrock>();
	if (name == "potential") return std::make_unique<Potential>();
	if (name == "ackley")    return std::make_unique<Ackley>();
	if (name == "sphere") return std::make_unique<Sphere>();
	if (name == "griewank") return std::make_unique<Griewank>();
	if (name == "levy") return std::make_unique<Levy>();
	if (name == "attractivesector") return std::make_unique<AttractiveSector>();
	if (name == "bohachevsky1") return std::make_unique<Bohachevsky1>();
	if (name == "bohachevsky2") return std::make_unique<Bohachevsky2>();
	if (name == "bohachevsky3") return std::make_unique<Bohachevsky3>();
	if (name == "branin") return std::make_unique<Branin>();
	if (name == "camel") return std::make_unique<Camel>();
	if (name == "cigar") return std::make_unique<Cigar>();
	if (name == "cosinemixture") return std::make_unique<CosineMixture>();
	if (name == "differentpowers") return std::make_unique<DifferentPowers>();
	if (name == "diracproblem") return std::make_unique<DiracProblem>();
	if (name == "easom") return std::make_unique<Easom>();
	if (name == "ellipsoidal") return std::make_unique<Ellipsoidal>();
	if (name == "equalmaxima") return std::make_unique<EqualMaxima>();
	if (name == "expotential") return std::make_unique<Expotential>();
	if (name == "goldstein") return std::make_unique<Goldstein>();
	if (name == "griewankrosenbrock") return std::make_unique<GriewankRosenbrock>();
	if (name == "hansen") return std::make_unique<Hansen>();
	if (name == "hartmann3") return std::make_unique<Hartmann3>();
	if (name == "hartmann6") return std::make_unique<Hartmann6>();
	if (name == "rastrigin2") return std::make_unique<Rastrigin2>();
	if (name == "rotatedrosenbrock") return std::make_unique<RotatedRosenbrock>();
	if (name == "shekel5")  return std::make_unique<Shekel5>();
	if (name == "shekel7")  return std::make_unique<Shekel7>();
	if (name == "shekel10") return std::make_unique<Shekel10>();
	if (name == "shubert") return std::make_unique<Shubert>();	
	if (name == "stepellipsoidal") return std::make_unique<StepEllipsoidal>();
	if (name == "test2n") return std::make_unique<optimsolution::Test2n>();
	if (name == "test30n") return std::make_unique<Test30n>();
	if (name == "antennaarray") return std::make_unique<optimsolution::AntennaArray>();
	if (name == "antennaula") {auto p = std::make_unique<optimsolution::AntennaULA>(); return p;}
	if (name == "bifunctionalcatalyst") return std::make_unique<optimsolution::BifunctionalCatalyst>();
	if (name == "bucherastrigin") return std::make_unique<optimsolution::BucheRastrigin>();
	if (name == "cassini") return std::make_unique<optimsolution::Cassini>();
	if (name == "ded1") return std::make_unique<optimsolution::DED1>();
	if (name == "ded2") return std::make_unique<optimsolution::DED2>();
	if (name == "eld1") return std::make_unique<optimsolution::ELD1>();
	if (name == "eld2") return std::make_unique<optimsolution::ELD2>();
	if (name == "eld3") return std::make_unique<optimsolution::ELD3>();
	if (name == "eld4") return std::make_unique<optimsolution::ELD4>();
	if (name == "eld5") return std::make_unique<optimsolution::ELD5>();
	if (name == "fmsynth") return std::make_unique<optimsolution::FMSynth>();
	if (name == "gallagher101") return std::make_unique<optimsolution::Gallagher101>();
	if (name == "gallagher21") return std::make_unique<optimsolution::Gallagher21>();
	if (name == "heatexchanger") return std::make_unique<optimsolution::HeatExchanger>();
	if (name == "himmelblau") return std::make_unique<optimsolution::Himmelblau>();
	if (name == "hydrothermal") return std::make_unique<optimsolution::Hydrothermal>();
	if (name == "ik6dof") return std::make_unique<optimsolution::IK6DOF>();
	if (name == "katsuura") return std::make_unique<optimsolution::Katsuura>();
	if (name == "lunacekbirastrigin") return std::make_unique<optimsolution::LunacekBiRastrigin>();
	if (name == "messenger") return std::make_unique<optimsolution::Messenger>();
	if (name == "michalewicz") return std::make_unique<optimsolution::Michalewicz>();
	if (name == "ofdmpower") return std::make_unique<optimsolution::OFDMPower>();
	if (name == "polyphase") return std::make_unique<optimsolution::Polyphase>();
	if (name == "portfoliomv") return std::make_unique<optimsolution::PortfolioMV>();
	if (name == "schaffer") return std::make_unique<optimsolution::Schaffer>();
	if (name == "schwefel") return std::make_unique<optimsolution::Schwefel>();
	if (name == "tandem") return std::make_unique<optimsolution::Tandem>();	
	if (name == "tersoffc") return std::make_unique<optimsolution::TersoffC>();
	if (name == "tersoffb") return std::make_unique<optimsolution::TersoffB>();	
	if (name == "tnep") return std::make_unique<optimsolution::TNEP>();
	if (name == "transmissionpricing") return std::make_unique<optimsolution::TransmissionPricing>();
	if (name == "vibratingplatform") return std::make_unique<optimsolution::VibratingPlatform>();
	if (name == "weierstrass") return std::make_unique<optimsolution::Weierstrass>();
	if (name == "wirelesscoverage") return std::make_unique<optimsolution::WirelessCoverage>();
	if (name == "zakharov") return std::make_unique<optimsolution::Zakharov>();
	if (name == "booth") return std::make_unique<optimsolution::Booth>();
	if (name == "beale") return std::make_unique<optimsolution::Beale>();
	if (name == "matyas") return std::make_unique<optimsolution::Matyas>();
	if (name == "mccormick") return std::make_unique<optimsolution::McCormick>();
	if (name == "colville") return std::make_unique<optimsolution::Colville>();
	if (name == "dixonprice") return std::make_unique<optimsolution::DixonPrice>();
	if (name == "trid") return std::make_unique<optimsolution::Trid>();
	if (name == "powell") return std::make_unique<optimsolution::Powell>();
	if (name == "alpine1") return std::make_unique<optimsolution::Alpine1>();
	if (name == "salomon") return std::make_unique<optimsolution::Salomon>();
	if (name == "whitley") return std::make_unique<optimsolution::Whitley>();
	if (name == "perm") return std::make_unique<optimsolution::Perm>();
	if (name == "cassini1") return std::make_unique<optimsolution::Cassini1>();
	if (name == "sagas") return std::make_unique<optimsolution::Sagas>();
	if (name == "gtoc1") return std::make_unique<optimsolution::GTOC1>();
	if (name == "rosetta") return std::make_unique<optimsolution::Rosetta>();
	if (name == "stirredtankreactor") return std::make_unique<optimsolution::StirredTankReactor>();
	if (name == "weldedbeam") return std::make_unique<optimsolution::WeldedBeam>();
	if (name == "speedreducer") return std::make_unique<optimsolution::SpeedReducer>();
	if (name == "pressurevessel") return std::make_unique<optimsolution::PressureVessel>();
	if (name == "springdesign") return std::make_unique<optimsolution::SpringDesign>();
	if (name == "cantileverbeam") return std::make_unique<optimsolution::CantileverBeam>();
	if (name == "threebartruss") return std::make_unique<optimsolution::ThreeBarTruss>();
	if (name == "geartrain") return std::make_unique<optimsolution::GearTrain>();
	if (name == "eggholder") return std::make_unique<optimsolution::Eggholder>();
	if (name == "crossintray") return std::make_unique<optimsolution::CrossInTray>();
	if (name == "holdertable") return std::make_unique<optimsolution::HolderTable>();
	if (name == "bukinn6") return std::make_unique<optimsolution::BukinN6>();
	if (name == "dropwave") return std::make_unique<optimsolution::DropWave>();
	if (name == "langermann") return std::make_unique<optimsolution::Langermann>();
	if (name == "vincent") return std::make_unique<optimsolution::Vincent>();
	if (name == "fiveunevenpeaktrap") return std::make_unique<optimsolution::FiveUnevenPeakTrap>();
	if (name == "sinusoidal") return std::make_unique<optimsolution::Sinusoidal>();
	if (name == "gascycle") return std::make_unique<optimsolution::GasCycle>();
	if (name == "gkls250") return std::make_unique<optimsolution::Gkls250>();
	if (name == "gkls350") return std::make_unique<optimsolution::Gkls350>();
	if (name == "gkls2100") return std::make_unique<optimsolution::Gkls2100>();
	if (name == "cec2022zakharov") return std::make_unique<optimsolution::CEC2022Zakharov>();	
	if (name == "cec2022rosenbrock") return std::make_unique<optimsolution::CEC2022Rosenbrock>();	
	if (name == "cec2022schafferf7") return std::make_unique<optimsolution::CEC2022SchafferF7>();	
	if (name == "cec2022noncontinuousrastrigin") return std::make_unique<optimsolution::CEC2022NoncontinuousRastrigin>();	
	if (name == "cec2022levy") return std::make_unique<optimsolution::CEC2022Levy>();	
	if (name == "cec2022hybrid2") return std::make_unique<optimsolution::CEC2022Hybrid2>();	
	if (name == "cec2022hybrid10") return std::make_unique<optimsolution::CEC2022Hybrid10>();	
	if (name == "cec2022hybrid6") return std::make_unique<optimsolution::CEC2022Hybrid6>();	
	if (name == "cec2022composition1") return std::make_unique<optimsolution::CEC2022Composition1>();	
	if (name == "cec2022composition2") return std::make_unique<optimsolution::CEC2022Composition2>();
	if (name == "cec2022composition6") return std::make_unique<optimsolution::CEC2022Composition6>();
	if (name == "cec2022composition7") return std::make_unique<optimsolution::CEC2022Composition7>();
	if (name.rfind("bbobf", 0) == 0 && name.size() > 5 &&
	    name.find_first_not_of("0123456789", 5) == std::string::npos) {
		const int fid = std::stoi(name.substr(5));
		if (fid >= 1 && fid <= 24) return std::make_unique<optimsolution::BBOB>(fid);
	}
	if (name == "cec2017f1") return std::make_unique<optimsolution::CEC2017F1>();
	if (name == "cec2017f3") return std::make_unique<optimsolution::CEC2017F3>();
	if (name == "cec2017f4") return std::make_unique<optimsolution::CEC2017F4>();
	if (name == "cec2017f5") return std::make_unique<optimsolution::CEC2017F5>();
	if (name == "cec2017f6") return std::make_unique<optimsolution::CEC2017F6>();
	if (name == "cec2017f7") return std::make_unique<optimsolution::CEC2017F7>();
	if (name == "cec2017f8") return std::make_unique<optimsolution::CEC2017F8>();
	if (name == "cec2017f9") return std::make_unique<optimsolution::CEC2017F9>();
	if (name == "cec2017f10") return std::make_unique<optimsolution::CEC2017F10>();
	if (name == "cec2017f11") return std::make_unique<optimsolution::CEC2017F11>();
	if (name == "cec2017f12") return std::make_unique<optimsolution::CEC2017F12>();
	if (name == "cec2017f13") return std::make_unique<optimsolution::CEC2017F13>();
	if (name == "cec2017f14") return std::make_unique<optimsolution::CEC2017F14>();
	if (name == "cec2017f15") return std::make_unique<optimsolution::CEC2017F15>();
	if (name == "cec2017f16") return std::make_unique<optimsolution::CEC2017F16>();
	if (name == "cec2017f17") return std::make_unique<optimsolution::CEC2017F17>();
	if (name == "cec2017f18") return std::make_unique<optimsolution::CEC2017F18>();
	if (name == "cec2017f19") return std::make_unique<optimsolution::CEC2017F19>();
	if (name == "cec2017f20") return std::make_unique<optimsolution::CEC2017F20>();
	if (name == "cec2017f21") return std::make_unique<optimsolution::CEC2017F21>();
	if (name == "cec2017f22") return std::make_unique<optimsolution::CEC2017F22>();
	if (name == "cec2017f23") return std::make_unique<optimsolution::CEC2017F23>();
	if (name == "cec2017f24") return std::make_unique<optimsolution::CEC2017F24>();
	if (name == "cec2017f25") return std::make_unique<optimsolution::CEC2017F25>();
	if (name == "cec2017f26") return std::make_unique<optimsolution::CEC2017F26>();
	if (name == "cec2017f27") return std::make_unique<optimsolution::CEC2017F27>();
	if (name == "cec2017f28") return std::make_unique<optimsolution::CEC2017F28>();
	if (name == "cec2017f29") return std::make_unique<optimsolution::CEC2017F29>();
	if (name == "cec2017f30") return std::make_unique<optimsolution::CEC2017F30>();
	// CEC 2013 LSGO (D = 1000)
	if (name == "cec2013lsgof1") return std::make_unique<optimsolution::CEC2013LSGOF1>();
	if (name == "cec2013lsgof2") return std::make_unique<optimsolution::CEC2013LSGOF2>();
	if (name == "cec2013lsgof3") return std::make_unique<optimsolution::CEC2013LSGOF3>();
	if (name == "cec2013lsgof4") return std::make_unique<optimsolution::CEC2013LSGOF4>();
	if (name == "cec2013lsgof5") return std::make_unique<optimsolution::CEC2013LSGOF5>();
	if (name == "cec2013lsgof6") return std::make_unique<optimsolution::CEC2013LSGOF6>();
	if (name == "cec2013lsgof7") return std::make_unique<optimsolution::CEC2013LSGOF7>();
	if (name == "cec2013lsgof8") return std::make_unique<optimsolution::CEC2013LSGOF8>();
	if (name == "cec2013lsgof9") return std::make_unique<optimsolution::CEC2013LSGOF9>();
	if (name == "cec2013lsgof10") return std::make_unique<optimsolution::CEC2013LSGOF10>();
	if (name == "cec2013lsgof11") return std::make_unique<optimsolution::CEC2013LSGOF11>();
	if (name == "cec2013lsgof12") return std::make_unique<optimsolution::CEC2013LSGOF12>();
	if (name == "cec2013lsgof13") return std::make_unique<optimsolution::CEC2013LSGOF13>();
	if (name == "cec2013lsgof14") return std::make_unique<optimsolution::CEC2013LSGOF14>();
	if (name == "cec2013lsgof15") return std::make_unique<optimsolution::CEC2013LSGOF15>();
	if (name == "zdt1") return std::make_unique<optimsolution::ZDT1>();
	if (name == "zdt2") return std::make_unique<optimsolution::ZDT2>();
	if (name == "zdt3") return std::make_unique<optimsolution::ZDT3>();
	if (name == "zdt4") return std::make_unique<optimsolution::ZDT4>();
	
	if (name == "weatherirrigation") return std::make_unique<optimsolution::WeatherIrrigation>();	
	if (name == "interceptorguidance") return std::make_unique<optimsolution::InterceptorGuidance>();
	if (name == "smartportenergy") return std::make_unique<optimsolution::SmartPortEnergy>();	
	if (name == "datacentercooling") return std::make_unique<optimsolution::DataCenterCooling>();		
	    return nullptr;
}

std::unique_ptr<Optimizer> makeMethod(const std::string& raw) {
    auto name = toLower(raw);

    if (name == "arq")   return std::make_unique<ARQ>();
    if (name == "de")    return std::make_unique<DE>();
	if (name == "pso")   return std::unique_ptr<Optimizer>(new PSO());
	if (name == "mscso") return std::unique_ptr<Optimizer>(new MSCSO());
	if (name == "emscso") return std::unique_ptr<Optimizer>(new EMSCSO());
	if (name == "turbo") return std::unique_ptr<Optimizer>(new TuRBO());
	if (name == "rembo") return std::unique_ptr<Optimizer>(new REMBO());
	if (name == "ccdg2") return std::unique_ptr<Optimizer>(new CCDG2());
	if (name == "shadeils") return std::unique_ptr<Optimizer>(new SHADEILS());
	if (name == "grace") return std::unique_ptr<Optimizer>(new GRACE());
	if (name == "qhop") return std::unique_ptr<Optimizer>(new QHOP());
	if (name == "mts") return std::unique_ptr<Optimizer>(new MTS());
	if (name == "mos") return std::unique_ptr<Optimizer>(new MOS());
	if (name == "mlshadespa") return std::unique_ptr<Optimizer>(new MLSHADESPA());
	if (name == "ccrdg3") return std::unique_ptr<Optimizer>(new CCRDG3());
	if (name == "snake") return std::unique_ptr<Optimizer>(new SnakeOptimizer());
	if (name == "flood") return std::unique_ptr<Optimizer>(new FloodAlgorithm());
	if (name == "cpo") return std::unique_ptr<Optimizer>(new CPO());
	if (name == "wso") return std::unique_ptr<Optimizer>(new WSO());
	if (name == "cso") return std::unique_ptr<Optimizer>(new CSO());
	if (name == "lmmaes") return std::unique_ptr<Optimizer>(new LMMAES());
	if (name == "vkdcmaes") return std::unique_ptr<Optimizer>(new VkDCMAES());
	if (name == "rmes") return std::unique_ptr<Optimizer>(new RmES());
	if (name == "mmes") return std::unique_ptr<Optimizer>(new MMES());
	if (name == "ga")    return std::unique_ptr<Optimizer>(new GA());
	if (name == "aco")  return std::make_unique<ACO>();	
	if (name == "acor")  return std::make_unique<ACOR>();
	if (name == "sa")    return std::make_unique<SA>();
	// Ablation variants of the integrity audit (--audit --with-variants); not in listMethodNames().
#ifdef OPTIMSOLUTION_ABLATION
	if (name == "woa_ti") return std::make_unique<WOA_TI>();
	if (name == "gwo_ti") return std::make_unique<GWO_TI>();
	if (name == "sca_ti") return std::make_unique<SCA_TI>();
	if (name == "hho_ti") return std::make_unique<HHO_TI>();
	if (name == "hba_ti") return std::make_unique<HBA_TI>();
	if (name == "eo_ti") return std::make_unique<EO_TI>();
	if (name == "mpa_ti") return std::make_unique<MPA_TI>();
	if (name == "jaya_ti") return std::make_unique<JAYA_TI>();
	if (name == "tlbo_ti") return std::make_unique<TLBO_TI>();
	if (name == "mscso_ti") return std::make_unique<MSCSO_TI>();
	if (name == "emscso_ti") return std::make_unique<EMSCSO_TI>();
	if (name == "mewoa_ti") return std::make_unique<MEWOA_TI>();
	if (name == "peao_ti") return std::make_unique<PEAO_TI>();
#endif
	if (name == "woa") 	 return std::make_unique<WOA>();
	if (name == "mewoa") return std::make_unique<MEWOA>();
	if (name == "rdex")  return std::make_unique<RDEx>();
	if (name == "rde")   return std::make_unique<RDE>();
	if (name == "peao")  return std::make_unique<PEAO>();
	if (name == "abc")   return std::make_unique<ABC>();
	if (name == "gwo")   return std::make_unique<GWO>();
	if (name == "egco")  return std::make_unique<EGCO>();
	if (name == "gao")   return std::make_unique<GAO>();
	if (name == "ppso") return std::make_unique<PPSO>();
	if (name == "pde") return std::make_unique<optimsolution::PDE>();
	if (name == "pga") return std::make_unique<optimsolution::PGA>();
	if (name == "psioa") return std::make_unique<optimsolution::PSIOA>();
	if (name == "sioa") return std::make_unique<optimsolution::SIOA>();
	if (name == "sao") return std::make_unique<optimsolution::SAO>();
	if (name == "psao") return std::make_unique<optimsolution::PSAO>();	
	if (name == "bho") return std::make_unique<optimsolution::BHO>();	
	if (name == "tridentde") return std::make_unique<optimsolution::TRIDENTDE>();
	if (name == "mlshaderl") return std::make_unique<optimsolution::mLSHADE_RL>();
	if (name == "jso") return std::make_unique<optimsolution::JSO>();
	if (name == "mjso") return std::make_unique<optimsolution::MJSO>();
	if (name == "ea4eig") return std::make_unique<optimsolution::EA4Eig>();
	if (name == "ude3") return std::make_unique<optimsolution::UDE3>();	
	if (name == "jde") return std::make_unique<optimsolution::jDE>();
	if (name == "sade") return std::make_unique<optimsolution::SaDE>();
	if (name == "cmaes") return std::make_unique<optimsolution::CMAES>();
	if (name == "clpso") return std::make_unique<optimsolution::CLPSO>();	
	if (name == "tlbo") return std::make_unique<optimsolution::TLBO>();
	if (name == "jaya") return std::make_unique<optimsolution::JAYA>();
	if (name == "sca") return std::make_unique<optimsolution::SCA>();	
	if (name == "fa") return std::make_unique<optimsolution::FA>();	
	if (name == "ba") return std::make_unique<optimsolution::BA>();	
	if (name == "hs") return std::make_unique<optimsolution::HS>();	
	if (name == "cs") return std::make_unique<optimsolution::CS>();	
	if (name == "so") return std::make_unique<optimsolution::SO>();	
	if (name == "gsa") return std::make_unique<optimsolution::GSA>();
	if (name == "alo") return std::make_unique<optimsolution::ALO>();	
	if (name == "hho") return std::make_unique<optimsolution::HHO>();	
	if (name == "mfo") return std::make_unique<optimsolution::MFO>();	
	if (name == "mvo") return std::make_unique<optimsolution::MVO>();		
	if (name == "sma") return std::make_unique<optimsolution::SMA>();
	if (name == "mpa") return std::make_unique<optimsolution::MPA>();	
	if (name == "eo") return std::make_unique<optimsolution::EO>();
	if (name == "wca") return std::make_unique<optimsolution::WCA>();	
	if (name == "kh") return std::make_unique<optimsolution::KH>();
	if (name == "hba") return std::make_unique<optimsolution::HBA>();		
	if (name == "arq2") return std::make_unique<optimsolution::ARQ2>();
	if (name == "ude") return std::make_unique<optimsolution::UDE>();
	if (name == "atde") return std::make_unique<optimsolution::ATDE>();
	if (name == "gahs") return std::make_unique<optimsolution::GAHS>();
	if (name == "nlshadelbc") return std::make_unique<optimsolution::NLSHADELBC>();	
	if (name == "lracmaes") return std::make_unique<optimsolution::LRACMAES>();
	if (name == "lmcmaes") return std::make_unique<optimsolution::LMCMAES>();
	if (name == "sparq") return std::make_unique<optimsolution::SPARQ>();	
	if (name == "lsrtde") return std::make_unique<optimsolution::LSRTDE>();
	if (name == "imspsodni") return std::make_unique<optimsolution::IMSPSODNI>();
	if (name == "spso2011") return std::make_unique<optimsolution::SPSO2011>();
	if (name == "hclpso") return std::make_unique<optimsolution::HCLPSO>();
	if (name == "olpso") return std::make_unique<optimsolution::OLPSO>();
	if (name == "glpso") return std::make_unique<optimsolution::GLPSO>();
	if (name == "apso") return std::make_unique<optimsolution::APSO>();
	if (name == "dmspso") return std::make_unique<optimsolution::DMSPSO>();
	
    // Nature-inspired methods added 2026 (sources in each header)
    if (name == "bbo")     return std::make_unique<optimsolution::BBO>();
    if (name == "clonalg") return std::make_unique<optimsolution::CLONALG>();
    if (name == "ssa")     return std::make_unique<optimsolution::SSA>();
    if (name == "ao")      return std::make_unique<optimsolution::AO>();
    if (name == "hgs")     return std::make_unique<optimsolution::HGS>();
    if (name == "run")     return std::make_unique<optimsolution::RUN>();
    if (name == "info")    return std::make_unique<optimsolution::INFO>();
    if (name == "rime")    return std::make_unique<optimsolution::RIME>();
    if (name == "gjo")    return std::make_unique<optimsolution::GJO>();
    if (name == "bwo")    return std::make_unique<optimsolution::BWO>();
    if (name == "ngo")    return std::make_unique<optimsolution::NGO>();
    if (name == "dbo")    return std::make_unique<optimsolution::DBO>();
    if (name == "golf")   return std::make_unique<optimsolution::GolfOA>();
    if (name == "avoa")   return std::make_unique<optimsolution::AVOA>();
    if (name == "rsa")    return std::make_unique<optimsolution::RSA>();
    if (name == "da")     return std::make_unique<optimsolution::DA>();
    if (name == "coa")    return std::make_unique<optimsolution::COA>();
    if (name == "jade")       return std::make_unique<optimsolution::SHADEFamily>(optimsolution::SHADEFamily::Kind::JADE);
    if (name == "shade")      return std::make_unique<optimsolution::SHADEFamily>(optimsolution::SHADEFamily::Kind::SHADE);
    if (name == "lshade")     return std::make_unique<optimsolution::SHADEFamily>(optimsolution::SHADEFamily::Kind::LSHADE);
    if (name == "ipopcmaes")  return std::make_unique<optimsolution::RestartCMAES>(false);
    if (name == "bipopcmaes") return std::make_unique<optimsolution::RestartCMAES>(true);
    if (name == "direct")     return std::make_unique<optimsolution::DIRECT>(false);
    if (name == "directl")    return std::make_unique<optimsolution::DIRECT>(true);
    if (name == "chs")        return std::make_unique<optimsolution::CHS>();
    if (name == "fbtde")      return std::make_unique<optimsolution::FBTDE>();

    // Local methods gd/lbfgs/bfgs/nm/cg/ncg/adam: one name each, a real
    // stand-alone optimizer in every run mode, and the same name/section as
    // local_method / end_local_method (see include/local_methods.h).
    if (LocalMethod::isLocalName(name)) return std::make_unique<LocalMethod>(name);
	

    return nullptr;
}

std::vector<std::string> listProblemNames() {
    // NOTE: keep this list in sync with makeProblem().
    // Returned identifiers are short names accepted by the CLI/GUI.
    return {
        "datacentercooling","smartportenergy","weatherirrigation","cec2022composition7","cec2022composition6","cec2022composition2","cec2022composition1","cec2022hybrid6","cec2022hybrid10","cec2022hybrid2","cec2022levy", "cec2022noncontinuousrastrigin","cec2022schafferf7","cec2022rosenbrock","cec2022zakharov","bbobf1","bbobf2","bbobf3","bbobf4","bbobf5","bbobf6","bbobf7","bbobf8","bbobf9","bbobf10","bbobf11","bbobf12","bbobf13","bbobf14","bbobf15","bbobf16","bbobf17","bbobf18","bbobf19","bbobf20","bbobf21","bbobf22","bbobf23","bbobf24","cec2017f1","cec2017f3","cec2017f4","cec2017f5","cec2017f6","cec2017f7","cec2017f8","cec2017f9","cec2017f10","cec2017f11","cec2017f12","cec2017f13","cec2017f14","cec2017f15","cec2017f16","cec2017f17","cec2017f18","cec2017f19","cec2017f20","cec2017f21","cec2017f22","cec2017f23","cec2017f24","cec2017f25","cec2017f26","cec2017f27","cec2017f28","cec2017f29","cec2017f30","cec2013lsgof1","cec2013lsgof2","cec2013lsgof3","cec2013lsgof4","cec2013lsgof5","cec2013lsgof6","cec2013lsgof7","cec2013lsgof8","cec2013lsgof9","cec2013lsgof10","cec2013lsgof11","cec2013lsgof12","cec2013lsgof13","cec2013lsgof14","cec2013lsgof15","zdt1","zdt2","zdt3","zdt4","rastrigin","rosenbrock","potential","ackley","sphere","griewank","levy",
        "booth","beale","matyas","mccormick","colville","dixonprice","trid","powell","alpine1","salomon","whitley","perm",
        "cassini1","sagas","gtoc1","rosetta","stirredtankreactor",
        "weldedbeam","speedreducer","pressurevessel","springdesign","cantileverbeam","threebartruss","geartrain",
        "eggholder","crossintray","holdertable","bukinn6","dropwave","langermann","vincent","fiveunevenpeaktrap",
        "attractivesector","bohachevsky1","bohachevsky2","bohachevsky3","branin","camel",
        "cigar","cosinemixture","differentpowers","diracproblem","easom","ellipsoidal",
        "equalmaxima","expotential","goldstein","griewankrosenbrock","hansen","hartmann3",
        "hartmann6","rastrigin2","rotatedrosenbrock","shekel5","shekel7","shekel10",
        "shubert","stepellipsoidal","test2n","test30n","antennaarray","antennaula",
        "bifunctionalcatalyst","bucherastrigin","cassini","ded1","ded2","eld1","eld2",
        "eld3","eld4","eld5","fmsynth","gallagher101","gallagher21","heatexchanger",
        "himmelblau","hydrothermal","ik6dof","katsuura","lunacekbirastrigin","messenger",
        "michalewicz","ofdmpower","polyphase","portfoliomv","schaffer","schwefel",
        "tandem","tersoffc","tersoffb","tnep","transmissionpricing","vibratingplatform",
        "weierstrass","wirelesscoverage","zakharov","sinusoidal","gascycle",
        "gkls250","gkls350","gkls2100","interceptorguidance"};
}

std::vector<std::string> listAblationVariantNames() {
#ifdef OPTIMSOLUTION_ABLATION
    return { "woa_ti", "gwo_ti", "sca_ti", "hho_ti", "hba_ti", "eo_ti", "mpa_ti", "jaya_ti", "tlbo_ti", "mscso_ti", "emscso_ti", "mewoa_ti", "peao_ti" };
#else
    return {};
#endif
}

std::vector<std::string> listMethodNames() {
    // NOTE: keep this list in sync with makeMethod().
    return {
        "sparq","lsrtde","imspsodni","spso2011","hclpso","olpso","glpso","apso","dmspso","mscso","emscso","turbo","rembo","ccdg2","shadeils","grace","qhop","mts","mos","mlshadespa","ccrdg3","snake","flood","cpo","wso","cso","lmmaes","vkdcmaes","rmes","mmes","lmcmaes","lracmaes","nlshadelbc","gahs","ude","atde", "arq","arq2","de","pso","ga","gd","aco","acor","sa","woa","mewoa","abc","gwo","rdex","rde","peao",
        "egco","gao","ppso","pde","pga","psioa","sioa","sao","psao","bho","tridentde",
        "mlshaderl","jso","mjso","ea4eig","ude3","jade","shade","lshade","jde","sade","cmaes","ipopcmaes","bipopcmaes","clpso","tlbo","jaya","sca","fa","ba","hs","cs","so","gsa","alo","hho","mfo","bbo","clonalg","ssa","ao","hgs","run","info","rime","gjo","bwo","ngo","dbo","golf","avoa","rsa","da","coa","direct","directl","chs","fbtde","mvo","sma","mpa","eo","wca","kh","hba", "nm","lbfgs","bfgs",
        "cg","ncg","adam","mtsls1","sw","lbfgsb","hj","powell","rosen","cma11","bobyqa"
    };
}

// -----------------------------------------------------------------------------
// Multi-objective (optional; additive)
// -----------------------------------------------------------------------------
bool isMultiObjectiveProblem(const std::string& name) {
    // Deliberately an explicit allowlist rather than "construct every known
    // problem and call init(2) to see what happens": several problems in
    // this codebase have effectively fixed/large dimensions baked into their
    // name and internals (e.g. gkls250, gkls350, gkls2100, ik6dof, antenna
    // arrays, TNEP's fixed 6-node/11-line network...). Probing all of them
    // with an arbitrary small dimension at GUI startup risks undefined
    // behavior (out-of-bounds access, etc.) that a try/catch cannot save,
    // rather than a safe, catchable exception. Add a name here only once a
    // problem has actually been given a numObjectives()>=2 override AND been
    // verified to init() safely at a small probe dimension.
    static const std::vector<std::string> kKnownMultiObjective = {
        "portfoliomv", "zdt1", "zdt2", "zdt3", "zdt4", "interceptorguidance",
    };
    const std::string lname = toLower(name);
    for (const auto& n : kKnownMultiObjective) {
        if (n == lname) return true;
    }
    return false;
}

std::vector<std::string> listMultiObjectiveProblemNames() {
    std::vector<std::string> out;
    for (const auto& name : listProblemNames()) {
        if (isMultiObjectiveProblem(name)) out.push_back(name);
    }
    return out;
}

std::vector<std::string> listMultiObjectiveMethodNames() {
    // NOTE: keep this list in sync with makeMultiObjectiveMethod().
    return { "nsga2", "moead", "mopso" };
}

std::unique_ptr<MOOOptimizer> makeMultiObjectiveMethod(const std::string& raw) {
    auto name = toLower(raw);
    if (name == "nsga2") return std::make_unique<NSGA2>();
    if (name == "moead") return std::make_unique<MOEAD>();
    if (name == "mopso") return std::make_unique<MOPSO>();
    return nullptr;
}

} // namespace optimsolution
