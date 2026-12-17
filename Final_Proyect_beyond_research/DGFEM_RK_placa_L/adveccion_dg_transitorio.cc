// Adveccion pura transitoria en placa en L con DG y flujo upwind
//
//   dphi/dt + u.grad(phi) = 0     u = (-y, x)      div u = 0
//   Omega = [0,1]x[0,1] menos la muesca [0,0.5]x[0,0.5]
//   phi(x,y,0) = 0
//   Entrada (u.n < 0): y=0 con x>0.5 -> phi=1,  x=1 -> phi=0,
//                      tope de la muesca y=0.5 con x<0.5 -> phi=0
//   Salida (u.n > 0): no se impone nada
//   T = 2
//
// Semidiscreto:   M da/dt + A a = b
//   M  masa, bloque diagonal porque las bases DG no se solapan
//   A  adveccion con flujo upwind, ensamblada con cell, face y boundary worker
//   b  aporte del dato de entrada
//
// Dos integradores en el tiempo, seleccionables por linea de comandos
//   theta scheme   (M + theta dt A) a^{n+1} = (M - (1-theta) dt A) a^n + dt b
//   Runge-Kutta explicito sobre  da/dt = G(a) = M^{-1} (b - A a)
//
// Sin SIPG ni termino de difusion, el problema es meramente convectivo

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/utilities.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/precondition_block.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/matrix_tools.h>

#include <deal.II/meshworker/mesh_loop.h>
#include <deal.II/meshworker/scratch_data.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

namespace AdveccionDG
{
  using namespace dealii;

  // Campo de velocidad u = -y i + x j
  template <int dim>
  Tensor<1, dim> velocidad(const Point<dim> &p)
  {
    Tensor<1, dim> u;
    u[0] = -p[1];
    u[1] = p[0];
    return u;
  }

  // Dato de entrada g segun el boundary_id marcado en la malla
  double dato_entrada(const types::boundary_id id)
  {
    return (id == 1) ? 1.0 : 0.0;
  }

  // Aporte de una cara interior, compartido por las dos celdas vecinas
  struct CopyDataFace
  {
    FullMatrix<double>                   cell_matrix;
    std::vector<types::global_dof_index> joint_dof_indices;
  };

  // Aporte de una celda mas los de sus caras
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

  enum class Integrador
  {
    theta,
    runge_kutta
  };

  template <int dim>
  class Problema
  {
  public:
    Problema(const unsigned int grado,
             const unsigned int refinamientos,
             const Integrador   integrador,
             const double       theta,
             const unsigned int orden_rk,
             const double       cfl);

    void run();

  private:
    void crear_malla();
    void preparar_sistema();
    void ensamblar_matrices();
    void calcular_paso_de_tiempo();

    // k = M^{-1} (b - A a)
    void evaluar_G(const Vector<double> &a, Vector<double> &k);

    void paso_theta();
    void paso_runge_kutta();

    void salida(const unsigned int indice) const;

    const unsigned int grado;
    const unsigned int refinamientos;
    const Integrador   integrador;
    const double       theta;
    const unsigned int orden_rk;
    const double       cfl;
    const double       t_final = 2.0;

    Triangulation<dim> triangulation;
    const MappingQ1<dim> mapping;
    const FE_DGQ<dim>    fe;
    DoFHandler<dim>      dof_handler;

    const QGauss<dim>     quadrature;
    const QGauss<dim - 1> face_quadrature;

    SparsityPattern      sparsity_pattern;
    SparseMatrix<double> mass_matrix;      // M
    SparseMatrix<double> advection_matrix; // A
    SparseMatrix<double> system_matrix;    // M + theta dt A
    SparseMatrix<double> rhs_matrix;       // M - (1-theta) dt A

    Vector<double> rhs_vector; // b
    Vector<double> solution;   // a
    Vector<double> tmp;

    // Block Jacobi con un bloque por celda, para M es la inversa exacta
    PreconditionBlockJacobi<SparseMatrix<double>> inversa_masa;
    // Precondicionador de GMRES para el sistema del theta scheme
    PreconditionBlockSSOR<SparseMatrix<double>> precond_sistema;

    double       dt         = 0.0;
    unsigned int n_pasos    = 0;
    double       tiempo     = 0.0;
    unsigned int paso_actual = 0;

    TimerOutput computing_timer;
  };

  template <int dim>
  Problema<dim>::Problema(const unsigned int grado,
                          const unsigned int refinamientos,
                          const Integrador   integrador,
                          const double       theta,
                          const unsigned int orden_rk,
                          const double       cfl)
    : grado(grado)
    , refinamientos(refinamientos)
    , integrador(integrador)
    , theta(theta)
    , orden_rk(orden_rk)
    , cfl(cfl)
    , mapping()
    , fe(grado)
    , dof_handler(triangulation)
    , quadrature(grado + 2)
    , face_quadrature(grado + 2)
    , computing_timer(std::cout, TimerOutput::summary, TimerOutput::wall_times)
  {}

  // Placa en L como union de dos rectangulos, mas el marcado de la entrada
  template <int dim>
  void Problema<dim>::crear_malla()
  {
    Triangulation<dim> rect1, rect2;

    GridGenerator::subdivided_hyper_rectangle(
      rect1, {2, 1}, Point<dim>(0.0, 0.5), Point<dim>(1.0, 1.0));
    GridGenerator::subdivided_hyper_rectangle(
      rect2, {1, 1}, Point<dim>(0.5, 0.0), Point<dim>(1.0, 0.5));

    GridGenerator::merge_triangulations(rect1, rect2, triangulation);
    triangulation.refine_global(refinamientos);

    // id 1 solo en el borde inferior con x>0.5, que es donde entra phi=1
    for (const auto &cell : triangulation.active_cell_iterators())
      for (const auto f : cell->face_indices())
        if (cell->face(f)->at_boundary())
          {
            const Point<dim> c = cell->face(f)->center();
            if (std::abs(c[1]) < 1e-8 && c[0] > 0.5)
              cell->face(f)->set_boundary_id(1);
            else
              cell->face(f)->set_boundary_id(0);
          }

    std::cout << "Celdas: " << triangulation.n_active_cells() << std::endl;
  }

  template <int dim>
  void Problema<dim>::preparar_sistema()
  {
    dof_handler.distribute_dofs(fe);
    std::cout << "DoFs: " << dof_handler.n_dofs() << std::endl;

    // flux porque en DG las celdas vecinas se acoplan por las caras
    DynamicSparsityPattern dsp(dof_handler.n_dofs());
    DoFTools::make_flux_sparsity_pattern(dof_handler, dsp);
    sparsity_pattern.copy_from(dsp);

    mass_matrix.reinit(sparsity_pattern);
    advection_matrix.reinit(sparsity_pattern);
    system_matrix.reinit(sparsity_pattern);
    rhs_matrix.reinit(sparsity_pattern);

    rhs_vector.reinit(dof_handler.n_dofs());
    solution.reinit(dof_handler.n_dofs());
    tmp.reinit(dof_handler.n_dofs());

    solution = 0.0; // condicion inicial phi = 0
  }

  template <int dim>
  void Problema<dim>::ensamblar_matrices()
  {
    TimerOutput::Scope t(computing_timer, "ensamble");

    // M no necesita caras, se arma con la rutina interna ya paralelizada
    MatrixCreator::create_mass_matrix(mapping,
                                      dof_handler,
                                      quadrature,
                                      mass_matrix);

    // Termino de volumen  -int_K phi_j u.grad(w_i)
    const auto cell_worker = [&](const auto                        &cell,
                                 MeshWorker::ScratchData<dim> &scratch_data,
                                 CopyData                     &copy_data) {
      const FEValues<dim> &fe_v = scratch_data.reinit(cell);
      copy_data.reinit(cell, fe_v.dofs_per_cell);

      const auto &q_points = fe_v.get_quadrature_points();
      const auto &JxW      = fe_v.get_JxW_values();

      for (unsigned int q = 0; q < q_points.size(); ++q)
        {
          const Tensor<1, dim> u = velocidad<dim>(q_points[q]);
          for (unsigned int i = 0; i < fe_v.dofs_per_cell; ++i)
            for (unsigned int j = 0; j < fe_v.dofs_per_cell; ++j)
              copy_data.cell_matrix(i, j) +=
                -u * fe_v.shape_grad(i, q) * fe_v.shape_value(j, q) * JxW[q];
        }
    };

    // Caras de frontera, salida a la matriz y entrada al lado derecho
    const auto boundary_worker = [&](const auto                   &cell,
                                     const unsigned int            face_no,
                                     MeshWorker::ScratchData<dim> &scratch_data,
                                     CopyData                     &copy_data) {
      const FEFaceValuesBase<dim> &fe_fv = scratch_data.reinit(cell, face_no);

      const auto &q_points = fe_fv.get_quadrature_points();
      const auto &JxW      = fe_fv.get_JxW_values();
      const auto &normals  = fe_fv.get_normal_vectors();

      const double g = dato_entrada(cell->face(face_no)->boundary_id());

      for (unsigned int q = 0; q < q_points.size(); ++q)
        {
          const double u_n = velocidad<dim>(q_points[q]) * normals[q];

          if (u_n > 0) // salida, phi* = phi interior
            {
              for (unsigned int i = 0; i < fe_fv.dofs_per_cell; ++i)
                for (unsigned int j = 0; j < fe_fv.dofs_per_cell; ++j)
                  copy_data.cell_matrix(i, j) += u_n *
                                                 fe_fv.shape_value(i, q) *
                                                 fe_fv.shape_value(j, q) *
                                                 JxW[q];
            }
          else // entrada, phi* = g y pasa al lado derecho
            {
              for (unsigned int i = 0; i < fe_fv.dofs_per_cell; ++i)
                copy_data.cell_rhs(i) +=
                  -u_n * g * fe_fv.shape_value(i, q) * JxW[q];
            }
        }
    };

    // Caras interiores, flujo upwind
    const auto face_worker = [&](const auto                   &cell,
                                 const unsigned int            f,
                                 const unsigned int            sf,
                                 const auto                   &ncell,
                                 const unsigned int            nf,
                                 const unsigned int            nsf,
                                 MeshWorker::ScratchData<dim> &scratch_data,
                                 CopyData                     &copy_data) {
      const FEInterfaceValues<dim> &fe_iv =
        scratch_data.reinit(cell, f, sf, ncell, nf, nsf);

      copy_data.face_data.emplace_back();
      CopyDataFace &cdf = copy_data.face_data.back();

      const unsigned int n_dofs = fe_iv.n_current_interface_dofs();
      cdf.joint_dof_indices     = fe_iv.get_interface_dof_indices();
      cdf.cell_matrix.reinit(n_dofs, n_dofs);

      const auto &q_points = fe_iv.get_quadrature_points();
      const auto &JxW      = fe_iv.get_JxW_values();
      const auto &normals  = fe_iv.get_normal_vectors();

      for (unsigned int q = 0; q < q_points.size(); ++q)
        {
          const double u_n = velocidad<dim>(q_points[q]) * normals[q];

          for (unsigned int i = 0; i < n_dofs; ++i)
            for (unsigned int j = 0; j < n_dofs; ++j)
              // el bool elige el lado aguas arriba, ahi esta el upwind
              cdf.cell_matrix(i, j) += fe_iv.jump_in_shape_values(i, q) *
                                       fe_iv.shape_value((u_n > 0), j, q) *
                                       u_n * JxW[q];
        }
    };

    AffineConstraints<double> constraints; // vacia, en DG no hay nodos colgantes
    constraints.close();

    const auto copier = [&](const CopyData &c) {
      constraints.distribute_local_to_global(c.cell_matrix,
                                             c.cell_rhs,
                                             c.local_dof_indices,
                                             advection_matrix,
                                             rhs_vector);
      for (const auto &cdf : c.face_data)
        constraints.distribute_local_to_global(cdf.cell_matrix,
                                               cdf.joint_dof_indices,
                                               advection_matrix);
    };

    const UpdateFlags flags = update_values | update_gradients |
                              update_quadrature_points | update_JxW_values;
    const UpdateFlags flags_cara = update_values | update_quadrature_points |
                                   update_JxW_values | update_normal_vectors;

    MeshWorker::ScratchData<dim> scratch_data(
      mapping, fe, quadrature, flags, face_quadrature, flags_cara);
    CopyData copy_data;

    // mesh_loop usa WorkStream por debajo, es la paralelizacion de memoria
    // compartida que veniamos usando desde el Step 9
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

    // M es bloque diagonal, invertir cada bloque da M^{-1} exacta
    inversa_masa.initialize(
      mass_matrix,
      PreconditionBlockJacobi<SparseMatrix<double>>::AdditionalData(
        fe.dofs_per_cell));
  }

  // dt por CFL,  dt = cfl * h / ((2p+1) |u|max)
  template <int dim>
  void Problema<dim>::calcular_paso_de_tiempo()
  {
    const double h_min = GridTools::minimal_cell_diameter(triangulation);

    double u_max = 0.0;
    for (const auto &cell : triangulation.active_cell_iterators())
      for (const auto v : cell->vertex_indices())
        u_max = std::max(u_max, velocidad<dim>(cell->vertex(v)).norm());

    const double dt_cfl = cfl * h_min / ((2.0 * grado + 1.0) * u_max);

    n_pasos = static_cast<unsigned int>(std::ceil(t_final / dt_cfl));
    dt      = t_final / n_pasos; // ajuste para caer exactamente en T

    std::cout << "h_min = " << h_min << "   |u|max = " << u_max
              << "\ndt = " << dt << "   pasos = " << n_pasos << std::endl;
  }

  // G(a) = M^{-1} (b - A a),  el lado derecho de da/dt = G(a)
  template <int dim>
  void Problema<dim>::evaluar_G(const Vector<double> &a, Vector<double> &k)
  {
    advection_matrix.vmult(tmp, a);
    tmp *= -1.0;
    tmp += rhs_vector;
    inversa_masa.vmult(k, tmp);
  }

  // (M + theta dt A) a^{n+1} = (M - (1-theta) dt A) a^n + dt b
  template <int dim>
  void Problema<dim>::paso_theta()
  {
    rhs_matrix.vmult(tmp, solution);
    tmp.add(dt, rhs_vector);

    SolverControl            control(2000, 1e-12 * std::max(1.0, tmp.l2_norm()));
    SolverGMRES<Vector<double>> solver(control);
    // solution entra como valor inicial, acelera la convergencia
    solver.solve(system_matrix, solution, tmp, precond_sistema);
  }

  // Etapas escritas a mano,  G no depende de t porque u, g y A son fijos
  template <int dim>
  void Problema<dim>::paso_runge_kutta()
  {
    const unsigned int n = dof_handler.n_dofs();
    Vector<double>     k1(n), k2(n), k3(n), k4(n), aux(n);

    if (orden_rk == 1) // Euler explicito
      {
        evaluar_G(solution, k1);
        solution.add(dt, k1);
      }
    else if (orden_rk == 2) // Heun
      {
        evaluar_G(solution, k1);

        aux = solution;
        aux.add(dt, k1);
        evaluar_G(aux, k2);

        solution.add(0.5 * dt, k1, 0.5 * dt, k2);
      }
    else // RK4 clasico
      {
        evaluar_G(solution, k1);

        aux = solution;
        aux.add(0.5 * dt, k1);
        evaluar_G(aux, k2);

        aux = solution;
        aux.add(0.5 * dt, k2);
        evaluar_G(aux, k3);

        aux = solution;
        aux.add(dt, k3);
        evaluar_G(aux, k4);

        solution.add(dt / 6.0, k1, dt / 3.0, k2);
        solution.add(dt / 3.0, k3, dt / 6.0, k4);
      }
  }

  template <int dim>
  void Problema<dim>::salida(const unsigned int indice) const
  {
    DataOut<dim> data_out;
    data_out.attach_dof_handler(dof_handler);
    // type_dof_data explicito, con grado 0 hay un DoF por celda y deal.II
    // no podria distinguirlo de un dato por celda
    data_out.add_data_vector(solution, "phi", DataOut<dim>::type_dof_data);
    data_out.build_patches(mapping, std::max(1u, grado));

    const std::string nombre =
      "solucion-" + Utilities::int_to_string(indice, 4) + ".vtu";
    std::ofstream output(nombre);
    data_out.write_vtu(output);
  }

  template <int dim>
  void Problema<dim>::run()
  {
    crear_malla();
    preparar_sistema();
    ensamblar_matrices();
    calcular_paso_de_tiempo();

    if (integrador == Integrador::theta)
      {
        // Matrices del paso, constantes porque dt y A no cambian
        system_matrix.copy_from(mass_matrix);
        system_matrix.add(theta * dt, advection_matrix);

        rhs_matrix.copy_from(mass_matrix);
        rhs_matrix.add(-(1.0 - theta) * dt, advection_matrix);

        precond_sistema.initialize(
          system_matrix,
          PreconditionBlockSSOR<SparseMatrix<double>>::AdditionalData(
            fe.dofs_per_cell));
      }

    salida(0);

    const unsigned int cada = std::max(1u, n_pasos / 100); // 100 archivos

    for (paso_actual = 1; paso_actual <= n_pasos; ++paso_actual)
      {
        TimerOutput::Scope t(computing_timer, "paso de tiempo");

        if (integrador == Integrador::theta)
          paso_theta();
        else
          paso_runge_kutta();

        tiempo += dt;

        if (paso_actual % cada == 0 || paso_actual == n_pasos)
          {
            salida(paso_actual / cada);
            // min y max delatan las oscilaciones de Gibbs si grado > 0
            std::cout << "t = " << tiempo << "   phi en ["
                      << *std::min_element(solution.begin(), solution.end())
                      << ", "
                      << *std::max_element(solution.begin(), solution.end())
                      << "]" << std::endl;
          }
      }
  }
} // namespace AdveccionDG


int main(int argc, char *argv[])
{
  try
    {
      using namespace AdveccionDG;

      // modo param grado refinamientos cfl hilos
      const std::string  modo  = (argc > 1) ? argv[1] : "rk";
      const double       param = (argc > 2) ? std::atof(argv[2]) : 2.0;
      const unsigned int grado = (argc > 3) ? std::atoi(argv[3]) : 1;
      const unsigned int refin = (argc > 4) ? std::atoi(argv[4]) : 4;
      const double       cfl   = (argc > 5) ? std::atof(argv[5]) : 0.3;

      if (argc > 6)
        MultithreadInfo::set_thread_limit(std::atoi(argv[6]));

      const Integrador integrador =
        (modo == "theta") ? Integrador::theta : Integrador::runge_kutta;

      const double       theta    = (modo == "theta") ? param : 0.0;
      const unsigned int orden_rk = (modo == "theta") ? 0 : static_cast<unsigned int>(param);

      std::cout << "Modo: " << modo << "   param: " << param
                << "   grado: " << grado << "   hilos: "
                << MultithreadInfo::n_threads() << std::endl;

      Problema<2> problema(grado, refin, integrador, theta, orden_rk, cfl);
      problema.run();
    }
  catch (std::exception &exc)
    {
      std::cerr << "Excepcion: " << exc.what() << std::endl;
      return 1;
    }
  catch (...)
    {
      std::cerr << "Excepcion desconocida." << std::endl;
      return 1;
    }

  return 0;
}
