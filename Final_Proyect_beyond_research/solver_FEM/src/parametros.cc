#include "parametros.h"

#include "discretizacion.h"
#include "integrador.h"
#include "problema.h"

using namespace dealii;

// Las listas de opciones válidas (p. ej. "galerkin|supg|dg") salen
// directamente de lo que haya REGISTRADO: si agregas un método nuevo,
// el .prm lo acepta sin tocar este archivo.
void Parametros::declarar(ParameterHandler &prm)
{
  const std::string problemas =
    RegistroProblema<2>::instancia().nombres();
  const std::string metodos =
    RegistroDiscretizacion<2>::instancia().nombres();
  const std::string integradores =
    RegistroIntegrador<2>::instancia().nombres();

  prm.enter_subsection("Problema");
  {
    prm.declare_entry("Nombre", "placa_L", Patterns::Selection(problemas),
                      "Problema fisico a resolver (" + problemas + ")");
    prm.declare_entry("Dimension", "2", Patterns::Integer(2, 3),
                      "Dimension espacial (2 o 3)");
    prm.declare_entry("Difusion", "0.005", Patterns::Double(0.0),
                      "Coeficiente de difusion eps");
    prm.declare_entry("Refinamientos iniciales", "2", Patterns::Integer(0),
                      "Refinamientos globales de la malla inicial");
  }
  prm.leave_subsection();

  prm.enter_subsection("Metodo");
  {
    prm.declare_entry("Nombre", "galerkin", Patterns::Selection(metodos),
                      "Metodo espacial (" + metodos + ")");
    prm.declare_entry("Grado", "3", Patterns::Integer(0),
                      "Grado polinomial del elemento finito");
    prm.declare_entry("Tau SUPG", "optimo", Patterns::Selection("optimo|raiz"),
                      "Solo SUPG. optimo: tau = (coth(Pe) - 1/Pe) h/(2|u|)  "
                      "(tu Ejercicio 3).  raiz: tau = 1/sqrt((2/dt)^2 + "
                      "(2|u|/h)^2 + (4 eps/h^2)^2)  (tu L_plate)");
    prm.declare_entry("Factor tau", "1.0", Patterns::Double(0.0),
                      "Solo SUPG. Multiplica a tau (para estudiar su efecto)");
  }
  prm.leave_subsection();

  prm.enter_subsection("Integrador");
  {
    prm.declare_entry("Nombre", "estacionario", Patterns::Selection(integradores),
                      "Avance en el tiempo (" + integradores + ")");
  }
  prm.leave_subsection();

  prm.enter_subsection("Tiempo");
  {
    prm.declare_entry("Tiempo final", "4.0", Patterns::Double(0.0));
    prm.declare_entry("Paso de tiempo", "0.002", Patterns::Double(0.0),
                      "dt fijo (se usa si CFL = 0)");
    prm.declare_entry("CFL", "0.0", Patterns::Double(0.0),
                      "Si > 0: dt = CFL h_min / ((2p+1) |u|max), recalculado "
                      "tras cada refinamiento");
    prm.declare_entry("Theta", "0.5", Patterns::Double(0.0, 1.0),
                      "theta: 0.5 Crank-Nicolson, 1.0 Euler implicito");
    prm.declare_entry("Orden RK", "4", Patterns::Integer(1, 4),
                      "rk: 1 Euler, 2 Heun, 3 SSP-RK3, 4 RK4 clasico");
    prm.declare_entry("Pasos entre refinamientos", "25", Patterns::Integer(0),
                      "0 = malla fija");
    prm.declare_entry("Pasos entre salidas", "10", Patterns::Integer(1));
  }
  prm.leave_subsection();

  prm.enter_subsection("Solver");
  {
    prm.declare_entry("Solver", "gmres", Patterns::Selection("gmres|directo"),
                      "Solver lineal");
    prm.declare_entry("Precondicionador", "auto",
                      Patterns::Selection("auto|ilu|ssor_bloque|jacobi|ninguno"),
                      "auto = el que sugiere el metodo");
    prm.declare_entry("Tolerancia", "1e-10", Patterns::Double(0.0),
                      "Tolerancia relativa a la norma del lado derecho");
    prm.declare_entry("Maximo de iteraciones", "5000", Patterns::Integer(1));
    prm.declare_entry("Vectores GMRES", "50", Patterns::Integer(1));
  }
  prm.leave_subsection();

  prm.enter_subsection("Refinamiento");
  {
    prm.declare_entry("Ciclos", "6", Patterns::Integer(1),
                      "Ciclos de adaptacion (estacionario)");
    prm.declare_entry("Fraccion a refinar", "0.2", Patterns::Double(0.0, 1.0));
    prm.declare_entry("Fraccion a engrosar", "0.1", Patterns::Double(0.0, 1.0));
    prm.declare_entry("Niveles extra maximos", "5", Patterns::Integer(0),
                      "Niveles por encima de la malla inicial");
  }
  prm.leave_subsection();

  prm.enter_subsection("Salida");
  {
    prm.declare_entry("Carpeta", "resultados", Patterns::Anything());
    prm.declare_entry("Prefijo", "solucion", Patterns::Anything());
    prm.declare_entry("Hilos", "0", Patterns::Integer(0),
                      "Hilos de ejecucion (0 = todos los disponibles)");
  }
  prm.leave_subsection();
}


void Parametros::leer(ParameterHandler &prm)
{
  prm.enter_subsection("Problema");
  problema                = prm.get("Nombre");
  dimension               = prm.get_integer("Dimension");
  difusion                = prm.get_double("Difusion");
  refinamientos_iniciales = prm.get_integer("Refinamientos iniciales");
  prm.leave_subsection();

  prm.enter_subsection("Metodo");
  metodo = prm.get("Nombre");
  grado      = prm.get_integer("Grado");
  tau_supg   = prm.get("Tau SUPG");
  factor_tau = prm.get_double("Factor tau");
  prm.leave_subsection();

  prm.enter_subsection("Integrador");
  integrador = prm.get("Nombre");
  prm.leave_subsection();

  prm.enter_subsection("Tiempo");
  tiempo_final        = prm.get_double("Tiempo final");
  paso_tiempo         = prm.get_double("Paso de tiempo");
  cfl                 = prm.get_double("CFL");
  theta               = prm.get_double("Theta");
  orden_rk            = prm.get_integer("Orden RK");
  pasos_refinamiento  = prm.get_integer("Pasos entre refinamientos");
  pasos_salida        = prm.get_integer("Pasos entre salidas");
  prm.leave_subsection();

  prm.enter_subsection("Solver");
  solver           = prm.get("Solver");
  precondicionador = prm.get("Precondicionador");
  tolerancia       = prm.get_double("Tolerancia");
  max_iteraciones  = prm.get_integer("Maximo de iteraciones");
  gmres_vectores   = prm.get_integer("Vectores GMRES");
  prm.leave_subsection();

  prm.enter_subsection("Refinamiento");
  ciclos            = prm.get_integer("Ciclos");
  fraccion_refinar  = prm.get_double("Fraccion a refinar");
  fraccion_coarsen  = prm.get_double("Fraccion a engrosar");
  niveles_extra_max = prm.get_integer("Niveles extra maximos");
  prm.leave_subsection();

  prm.enter_subsection("Salida");
  carpeta_salida = prm.get("Carpeta");
  prefijo_salida = prm.get("Prefijo");
  hilos          = prm.get_integer("Hilos");
  prm.leave_subsection();
}
