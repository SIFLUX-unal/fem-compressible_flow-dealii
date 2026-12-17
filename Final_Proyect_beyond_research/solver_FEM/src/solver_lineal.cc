#include "solver_lineal.h"

#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>

SolverLineal::SolverLineal(const Parametros &p)
  : tipo_solver(p.solver)
  , precond_prm(p.precondicionador)
  , tolerancia(p.tolerancia)
  , max_iteraciones(p.max_iteraciones)
  , gmres_vectores(p.gmres_vectores)
{}


void SolverLineal::inicializar(const SparseMatrix<double> &matriz,
                               const std::string          &precond_sugerido,
                               const unsigned int          tamano_bloque)
{
  S = &matriz;

  // ---- Solver directo: la factorización LU se hace aquí, una vez
  if (tipo_solver == "directo")
    {
#ifdef DEAL_II_WITH_UMFPACK
      directo = std::make_unique<SparseDirectUMFPACK>();
      directo->initialize(matriz);
      precond = "";
      return;
#else
      AssertThrow(false, ExcMessage("deal.II no fue compilado con UMFPACK."));
#endif
    }

  // ---- GMRES: se arma el precondicionador elegido
  precond = (precond_prm == "auto") ? precond_sugerido : precond_prm;

  if (precond == "ilu")
    {
      SparseILU<double>::AdditionalData datos;
      datos.extra_off_diagonals = 0; // ILU(0)
      ilu.initialize(matriz, datos);
    }
  else if (precond == "ssor_bloque")
    ssor_bloque.initialize(matriz, tamano_bloque);
  else if (precond == "jacobi")
    jacobi.initialize(matriz, 1.0);
}


unsigned int SolverLineal::resolver(const Vector<double> &r, Vector<double> &x)
{
  Assert(S != nullptr, ExcMessage("Llama a inicializar() antes de resolver()."));

  if (tipo_solver == "directo")
    {
      directo->vmult(x, r);
      return 0;
    }

  // Lado derecho nulo -> solución nula (evita una tolerancia de 0)
  if (r.l2_norm() == 0.0)
    {
      x = 0;
      return 0;
    }

  SolverControl control(max_iteraciones, tolerancia * r.l2_norm());
  SolverGMRES<Vector<double>> gmres(
    control, SolverGMRES<Vector<double>>::AdditionalData(gmres_vectores));

  if (precond == "ilu")
    gmres.solve(*S, x, r, ilu);
  else if (precond == "ssor_bloque")
    gmres.solve(*S, x, r, ssor_bloque);
  else if (precond == "jacobi")
    gmres.solve(*S, x, r, jacobi);
  else // "ninguno"
    gmres.solve(*S, x, r, PreconditionIdentity());

  return control.last_step();
}


std::string SolverLineal::descripcion() const
{
  return (tipo_solver == "directo") ? "directo (UMFPACK)" : "GMRES + " + precond;
}
