function P = CG( P0,ABS,R,A,H,cg_iter ,mu)
% optimize the dictionaries via Conjugate gradient 
 r0 = P0*(ABS*ABS')+(R'*R)*P0*(A*A')+0.5*P0*mu-H;  
 p0 = -r0;
 for i = 1:cg_iter
     Ap = p0*(ABS*ABS')+(R'*R)*p0*(A*A')+0.5*p0*mu; % AP
     pp1 = p0(:)'*Ap(:);

     a = (r0(:)')*r0(:)/pp1;
     P = P0+a*p0;
     r1 = r0+a*Ap;
     b1 = (r1(:)'*r1(:))/(r0(:)'*r0(:));
     p1 = -r1+b1*p0;
    
     p0 = p1;
     r0 = r1;
     P0=P;
     if norm(r0)<=0.001
         break;
     end
 end
 
 
