#include <deal.II/base/multithread_info.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/timer.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition_block.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/grid/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/meshworker/mesh_loop.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/derivative_approximation.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

using namespace dealii;


template <int dim>
Tensor<1, dim> campo_velocidad(const Point<dim> &p)
{
  Tensor<1, dim> u;
  u[0] = -p[1];
  u[1] = p[0];
  return u;
}

template <int dim>
double dato_entrada(const Point<dim> &p)
{
  return (std::abs(p[1]) < 1e-10) ? 1.0 : 0.0;
}


template <int dim>
struct ScratchData
{
  ScratchData(const Mapping<dim>        &mapping,
              const FiniteElement<dim>  &fe,
              const Quadrature<dim>     &quadrature,
              const Quadrature<dim - 1> &quadrature_face,
              const UpdateFlags update_flags = update_values |
                                               update_gradients |
                                               update_quadrature_points |
                                               update_JxW_values,
              const UpdateFlags interface_update_flags =
                update_values | update_gradients | update_quadrature_points |
                update_JxW_values | update_normal_vectors)
    : fe_values(mapping, fe, quadrature, update_flags)
    , fe_interface_values(mapping, fe, quadrature_face, interface_update_flags)
  {}

  ScratchData(const ScratchData<dim> &s)
    : fe_values(s.fe_values.get_mapping(),
                s.fe_values.get_fe(),
                s.fe_values.get_quadrature(),
                s.fe_values.get_update_flags())
    , fe_interface_values(s.fe_values.get_mapping(),
                          s.fe_values.get_fe(),
                          s.fe_interface_values.get_quadrature(),
                          s.fe_interface_values.get_update_flags())
  {}

  FEValues<dim>          fe_values;
  FEInterfaceValues<dim> fe_interface_values;
};

struct CopyDataFace
{
  FullMatrix<double>                   cell_matrix;
  std::vector<types::global_dof_index> joint_dof_indices;
};

struct CopyData
{
  FullMatrix<double>                   cell_matrix;
  Vector<double>                       cell_rhs;
  std::vector<types::global_dof_index> local_dof_indices;
  std::vector<CopyDataFace>            face_data;

  template <class Iterator>
  void reinit(const Iterator &cell, const unsigned int dofs_per_cell)
  {
    cell_matrix.reinit(dofs_per_cell, dofs_per_cell);
    cell_rhs.reinit(dofs_per_cell);
    local_dof_indices.resize(dofs_per_cell);
    cell->get_dof_indices(local_dof_indices);
  }
};


template <int dim>
class AdveccionDG
{
public:
  AdveccionDG(const unsigned int grado, const unsigned int n_ciclos);
  void run();

private:
  void crear_malla();
  void setup_system();
  void assemble_system();
  void solve();
  void refinar_malla();
  void output_results(const unsigned int ciclo) const;

  Triangulation<dim>    triangulation;
  const MappingQ1<dim>  mapping;
  const FE_DGQ<dim>     fe;
  DoFHandler<dim>       dof_handler;
  const QGauss<dim>     quadrature;
  const QGauss<dim - 1> quadrature_face;

  SparsityPattern      sparsity_pattern;
  SparseMatrix<double> system_matrix;
  Vector<double>       solution;
  Vector<double>       right_hand_side;

  const unsigned int n_ciclos;
};


template <int dim>
AdveccionDG<dim>::AdveccionDG(const unsigned int grado,
                              const unsigned int n_ciclos)
  : mapping()
  , fe(grado)
  , dof_handler(triangulation)
  , quadrature(grado + 1)
  , quadrature_face(grado + 1)
  , n_ciclos(n_ciclos)
{}


template <int dim>
void AdveccionDG<dim>::crear_malla()
{
  Triangulation<dim> inferior, superior;

  GridGenerator::subdivided_hyper_rectangle(inferior,
                                            {2u, 2u},
                                            Point<dim>(0.5, 0.0),
                                            Point<dim>(1.0, 0.5));
  GridGenerator::subdivided_hyper_rectangle(superior,
                                            {4u, 2u},
                                            Point<dim>(0.0, 0.5),
                                            Point<dim>(1.0, 1.0));
  GridGenerator::merge_triangulations(inferior, superior, triangulation);

  triangulation.refine_global(2);
}


template <int dim>
void AdveccionDG<dim>::setup_system()
{
  dof_handler.distribute_dofs(fe);

  DynamicSparsityPattern dsp(dof_handler.n_dofs());
  DoFTools::make_flux_sparsity_pattern(dof_handler, dsp);
  sparsity_pattern.copy_from(dsp);

  system_matrix.reinit(sparsity_pattern);
  solution.reinit(dof_handler.n_dofs());
  right_hand_side.reinit(dof_handler.n_dofs());
}


template <int dim>
void AdveccionDG<dim>::assemble_system()
{
  using Iterator = typename DoFHandler<dim>::active_cell_iterator;

  const auto cell_worker = [&](const Iterator   &cell,
                               ScratchData<dim> &scratch_data,
                               CopyData         &copy_data) {
    const unsigned int n_dofs =
      scratch_data.fe_values.get_fe().n_dofs_per_cell();

    copy_data.reinit(cell, n_dofs);
    scratch_data.fe_values.reinit(cell);

    const auto &q_points = scratch_data.fe_values.get_quadrature_points();
    const std::vector<double> &JxW = scratch_data.fe_values.get_JxW_values();

    for (unsigned int q = 0; q < q_points.size(); ++q)
      {
        const Tensor<1, dim> u = campo_velocidad(q_points[q]);

        for (unsigned int i = 0; i < n_dofs; ++i)
          for (unsigned int j = 0; j < n_dofs; ++j)
            copy_data.cell_matrix(i, j) +=
              -u * scratch_data.fe_values.shape_grad(i, q) *
              scratch_data.fe_values.shape_value(j, q) * JxW[q];
      }
  };

  const auto boundary_worker = [&](const Iterator   &cell,
                                   const unsigned int face_no,
                                   ScratchData<dim> &scratch_data,
                                   CopyData         &copy_data) {
    scratch_data.fe_interface_values.reinit(cell, face_no);
    const FEFaceValuesBase<dim> &fe_face =
      scratch_data.fe_interface_values.get_fe_face_values(0);

    const auto        &q_points       = fe_face.get_quadrature_points();
    const unsigned int n_facet_dofs   = fe_face.get_fe().n_dofs_per_cell();
    const std::vector<double>         &JxW      = fe_face.get_JxW_values();
    const std::vector<Tensor<1, dim>> &normales = fe_face.get_normal_vectors();

    for (unsigned int q = 0; q < q_points.size(); ++q)
      {
        const double u_n = campo_velocidad(q_points[q]) * normales[q];

        if (u_n > 0)
          {
            for (unsigned int i = 0; i < n_facet_dofs; ++i)
              for (unsigned int j = 0; j < n_facet_dofs; ++j)
                copy_data.cell_matrix(i, j) += fe_face.shape_value(i, q) *
                                               fe_face.shape_value(j, q) *
                                               u_n * JxW[q];
          }
        else
          {
            const double g = dato_entrada(q_points[q]);
            for (unsigned int i = 0; i < n_facet_dofs; ++i)
              copy_data.cell_rhs(i) +=
                -fe_face.shape_value(i, q) * g * u_n * JxW[q];
          }
      }
  };

  const auto face_worker = [&](const Iterator     &cell,
                               const unsigned int &f,
                               const unsigned int &sf,
                               const Iterator     &ncell,
                               const unsigned int &nf,
                               const unsigned int &nsf,
                               ScratchData<dim>   &scratch_data,
                               CopyData           &copy_data) {
    FEInterfaceValues<dim> &fe_iv = scratch_data.fe_interface_values;
    fe_iv.reinit(cell, f, sf, ncell, nf, nsf);

    const auto &q_points = fe_iv.get_quadrature_points();

    copy_data.face_data.emplace_back();
    CopyDataFace &copy_data_face = copy_data.face_data.back();

    const unsigned int n_dofs        = fe_iv.n_current_interface_dofs();
    copy_data_face.joint_dof_indices = fe_iv.get_interface_dof_indices();
    copy_data_face.cell_matrix.reinit(n_dofs, n_dofs);

    const std::vector<double>         &JxW      = fe_iv.get_JxW_values();
    const std::vector<Tensor<1, dim>> &normales = fe_iv.get_normal_vectors();

    for (unsigned int q = 0; q < q_points.size(); ++q)
      {
        const double u_n = campo_velocidad(q_points[q]) * normales[q];

        for (unsigned int i = 0; i < n_dofs; ++i)
          for (unsigned int j = 0; j < n_dofs; ++j)
            copy_data_face.cell_matrix(i, j) +=
              fe_iv.jump_in_shape_values(i, q) *
              fe_iv.shape_value((u_n > 0), j, q) * u_n * JxW[q];
      }
  };

  const AffineConstraints<double> constraints;
  const auto copier = [&](const CopyData &c) {
    constraints.distribute_local_to_global(c.cell_matrix,
                                           c.cell_rhs,
                                           c.local_dof_indices,
                                           system_matrix,
                                           right_hand_side);
    for (const auto &cdf : c.face_data)
      constraints.distribute_local_to_global(cdf.cell_matrix,
                                             cdf.joint_dof_indices,
                                             system_matrix);
  };

  ScratchData<dim> scratch_data(mapping, fe, quadrature, quadrature_face);
  CopyData         copy_data;

  MeshWorker::mesh_loop(dof_handler.begin_active(),
                        dof_handler.end(),
                        cell_worker,
                        copier,
                        scratch_data,
                        copy_data,
                        MeshWorker::assemble_own_cells |
                          MeshWorker::assemble_boundary_faces |
                          MeshWorker::assemble_own_interior_faces_once,
                        boundary_worker,
                        face_worker);
}


template <int dim>
void AdveccionDG<dim>::solve()
{
  SolverControl solver_control(2000, 1e-10 * right_hand_side.l2_norm());

  SolverGMRES<Vector<double>>::AdditionalData datos;
  datos.max_n_tmp_vectors = 100;
  SolverGMRES<Vector<double>> solver(solver_control, datos);

  PreconditionBlockSSOR<SparseMatrix<double>> preconditioner;
  preconditioner.initialize(system_matrix, fe.n_dofs_per_cell());

  solver.solve(system_matrix, solution, right_hand_side, preconditioner);

  std::cout << "  GMRES: " << solver_control.last_step() << " iteraciones"
            << std::endl;
}


template <int dim>
void AdveccionDG<dim>::refinar_malla()
{
  Vector<float> indicador(triangulation.n_active_cells());

  DerivativeApproximation::approximate_gradient(mapping,
                                                dof_handler,
                                                solution,
                                                indicador);

  unsigned int i = 0;
  for (const auto &cell : triangulation.active_cell_iterators())
    indicador(i++) *= std::pow(cell->diameter(), 1 + 1.0 * dim / 2);

  GridRefinement::refine_and_coarsen_fixed_fraction(triangulation,
                                                    indicador,
                                                    0.3,
                                                    0.1);
  triangulation.execute_coarsening_and_refinement();
}


template <int dim>
void AdveccionDG<dim>::output_results(const unsigned int ciclo) const
{
  DataOut<dim> data_out;
  data_out.attach_dof_handler(dof_handler);
  data_out.add_data_vector(solution, "phi");
  data_out.build_patches(mapping, fe.degree);

  const std::string nombre = "solucion-" + std::to_string(ciclo) + ".vtu";
  std::ofstream     salida(nombre);
  data_out.write_vtu(salida);
}


template <int dim>
void AdveccionDG<dim>::run()
{
  for (unsigned int ciclo = 0; ciclo < n_ciclos; ++ciclo)
    {
      std::cout << "Ciclo " << ciclo << ':' << std::endl;

      if (ciclo == 0)
        crear_malla();
      else
        refinar_malla();

      std::cout << "  Celdas activas: " << triangulation.n_active_cells()
                << std::endl;

      setup_system();
      std::cout << "  DoFs:           " << dof_handler.n_dofs() << std::endl;

      Timer t_ensamble;
      assemble_system();
      t_ensamble.stop();

      Timer t_solver;
      solve();
      t_solver.stop();

      std::cout << "  Tiempo ensamble: " << t_ensamble.wall_time() << " s"
                << "   solver: " << t_solver.wall_time() << " s" << std::endl;

      const auto mm = std::minmax_element(solution.begin(), solution.end());
      std::cout << "  phi_min = " << *mm.first << "   phi_max = " << *mm.second
                << std::endl;

      output_results(ciclo);
    }
}


int main(int argc, char **argv)
{
  try
    {
      if (argc > 1)
        MultithreadInfo::set_thread_limit(std::atoi(argv[1]));

      const unsigned int grado    = (argc > 2) ? std::atoi(argv[2]) : 2;
      const unsigned int n_ciclos = (argc > 3) ? std::atoi(argv[3]) : 6;

      std::cout << "Hilos disponibles: " << MultithreadInfo::n_threads()
                << std::endl;

      AdveccionDG<2> problema(grado, n_ciclos);
      problema.run();
    }
  catch (std::exception &exc)
    {
      std::cerr << "Excepción: " << exc.what() << std::endl;
      return 1;
    }
  catch (...)
    {
      std::cerr << "Excepción desconocida." << std::endl;
      return 1;
    }
  return 0;
}
