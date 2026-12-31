! Expose the upstream WRF v4.6.1 Kessler routine on a uniform grid.
subroutine reference(nx, nz, dt, dz, t, qv, qc, qr, rho, pi, rain) bind(c)
  use module_mp_kessler
  use iso_c_binding
  implicit none
  integer(c_int), value :: nx, nz
  real(c_float), value :: dt, dz
  real(c_float) :: t(nx,nz,1), qv(nx,nz,1), qc(nx,nz,1), qr(nx,nz,1)
  real(c_float) :: rho(nx,nz,1), pi(nx,nz,1), rain(nx,1)
  real :: z(nx,nz,1), depth(nx,nz,1), increment(nx,1)
  integer :: k
  depth = dz
  do k=1,nz
    z(:,k,1) = (k-0.5)*dz
  enddo
  call kessler(t,qv,qc,qr,rho,pi,dt,z,2.5e6,1004.,287./461.6, &
    0.6112,17.67,29.65,273.15,1000.,depth,rain,increment, &
    1,nx,1,1,1,nz,1,nx,1,1,1,nz,1,nx,1,1,1,nz)
end subroutine
