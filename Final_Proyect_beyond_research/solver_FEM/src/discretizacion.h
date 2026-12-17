// ---------------------------------------------------------------------
//  Discretizacion: el MÉTODO ESPACIAL (Galerkin, SUPG, DG...)
//
//  Es la clase abstracta que todos los métodos deben cumplir. Lo único que
//  cambia de un método a otro es:
//    - el elemento finito (FE_Q, FE_DGQ ...)
//    - las restricciones (nodos colgantes / Dirichlet fuerte, o ninguna en DG)
//    - el patrón de dispersión (make_sparsity_pattern / make_flux_...)
//    - el ensamble local de M, A y b
//  Todo lo demás (malla, solver, refinamiento, salida, tiempo) es común.
//
//  Sistema semidiscreto que produce:
//
//        M dphi/dt + A phi = b          (estacionario:  A phi = b)
//
//  El integrador (estacionario, theta, rk) decide qué hacer con M, A y b.
// ---------------------------------------------------------------------
#pragma once

#include "parametros.h"
#include "problema.h"
#include "registro.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>

#include <memory>
#include <string>

using namespace dealii;

template <int dim>
class Discretizacion
{
public:
  Discretizacion(Triangulation<dim>                  &malla,
                 std::unique_ptr<FiniteElement<dim>>  elemento)
    : fe_(std::move(elemento))
    , dofs_(malla)
  {}

  virtual ~Discretizacion() = default;

  // ----- Lo que CADA método debe implementar -----------------------------

  // Reparte DoFs, arma restricciones y patrón, y reinicia M, A y b.
  // Se llama después de crear la malla y después de cada refinamiento.
  virtual void preparar_sistema() = 0;

  // Llena M, A y b con el ensamble paralelo (mesh_loop / WorkStream).
  virtual void ensamblar() = 0;

  // Precondicionador que mejor le va a este método ("ilu", "ssor_bloque"...)
  virtual std::string precondicionador_sugerido() const = 0;

  // ----- Con comportamiento por defecto (se puede sobrescribir) ----------

  // Se aplica a la solución después de resolver o transferir
  // (nodos colgantes + Dirichlet fuerte en FE_Q; nada en DG)
  virtual void postproceso(Vector<double> &solucion) const
  {
    restricciones_.distribute(solucion);
  }

  // Tamaño de bloque para precondicionadores por bloques (DG: dofs por celda)
  virtual unsigned int tamano_bloque() const
  {
    return 1;
  }

  // El integrador avisa el paso de tiempo ANTES de ensamblar
  // (SUPG lo usa en tau; los demás métodos lo ignoran).
  virtual void fijar_paso_tiempo(double /*dt*/) {}

  // ¿Se puede aplicar M^{-1} de forma barata y exacta? (necesario para RK
  // explícito). En DG sí: M es diagonal por bloques. En FE_Q no.
  virtual bool admite_explicito() const
  {
    return false;
  }

  // x = M^{-1} r   (solo si admite_explicito())
  virtual void aplicar_masa_inversa(const Vector<double> & /*r*/,
                                    Vector<double> & /*x*/) const
  {
    AssertThrow(false,
                ExcMessage("Este metodo no ofrece M^{-1} explicita."));
  }

  // ----- Acceso de solo lectura para el resto del programa ---------------
  const DoFHandler<dim>    &dof_handler() const { return dofs_; }
  const FiniteElement<dim> &elemento() const { return *fe_; }
  const Mapping<dim>       &mapping() const { return mapping_; }
  types::global_dof_index   n_dofs() const { return dofs_.n_dofs(); }
  const SparsityPattern    &patron() const { return patron_; }

  const SparseMatrix<double> &matriz_A() const { return A_; }
  const SparseMatrix<double> &matriz_M() const { return M_; }
  const Vector<double>       &rhs_b() const { return b_; }

protected:
  // Orden de declaración importa: se destruyen al revés. El DoFHandler se
  // apoya en el elemento finito, y las matrices en el patrón de dispersión.
  std::unique_ptr<FiniteElement<dim>> fe_;
  DoFHandler<dim>                     dofs_;
  MappingQ1<dim>                      mapping_;
  AffineConstraints<double>           restricciones_;
  SparsityPattern                     patron_;
  SparseMatrix<double>                A_;
  SparseMatrix<double>                M_;
  Vector<double>                      b_;
};

template <int dim>
using RegistroDiscretizacion = Registro<Discretizacion<dim>,
                                        const Parametros &,
                                        const Problema<dim> &,
                                        Triangulation<dim> &>;
